from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from petseg.config import (
    BATCH_SIZE,
    CACHE_DIR,
    CHECKPOINT_DIR,
    IMAGES_DIR,
    TRAIN_SIZE,
    WEIGHT_DECAY,
    YOLO_DATASET_DIR,
    load_splits,
    training_epochs,
)
from petseg.data_io import load_image, load_trimap
from petseg.metrics import overlap_counts, scores_from_counts
from petseg.runtime import RETRAIN

YOLO_WEIGHTS = "yolo11s-seg.pt"
YOLO_BATCH = 16
YOLO_LR = 0.002
YOLO_OPTIMIZER = "AdamW"
COCO_CAT, COCO_DOG = 15, 16


def _pet_class_ids(model: YOLO) -> set[int]:
    names = model.names
    if isinstance(names, dict) and len(names) == 1 and names.get(0) == "pet":
        return {0}
    return {COCO_CAT, COCO_DOG}


def yolo_pet_prob(image_rgb: np.ndarray, model: YOLO, device: str) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    results = model.predict(image_rgb, device=device, verbose=False, retina_masks=True)
    prob = np.zeros((height, width), dtype=np.float32)
    if not results:
        return prob
    result = results[0]
    if result.masks is None or result.boxes is None:
        return prob
    allowed = _pet_class_ids(model)
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    masks = result.masks.data.cpu().numpy()
    for mask, cls_id, conf in zip(masks, classes, confs, strict=False):
        if cls_id not in allowed:
            continue
        if mask.shape != (height, width):
            mask = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
        prob = np.maximum(prob, mask.astype(np.float32) * float(conf))
    return np.clip(prob, 0.0, 1.0)


def _val_iou_dice_from_weights(weights_path: Path, device: str) -> tuple[float, float]:
    model = YOLO(str(weights_path))
    counts = []
    for name in load_splits()["val"]:
        image = load_image(name)
        trimap = load_trimap(name)
        prob = yolo_pet_prob(image, model, device)
        mask = (prob >= 0.5).astype(np.uint8)
        counts.append(overlap_counts(mask, trimap))
    iou, dice = scores_from_counts(np.array(counts))
    return float(iou.mean()), float(dice.mean())


def _mask_to_yolo_line(mask: np.ndarray, height: int, width: int) -> str | None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if contour.shape[0] < 3:
        return None
    points = contour.reshape(-1, 2).astype(np.float32)
    points[:, 0] /= width
    points[:, 1] /= height
    coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in points)
    return f"0 {coords}"


def prepare_yolo_dataset() -> Path:
    """Build YOLO-seg layout under cache/yolo_dataset with symlinks."""
    root = YOLO_DATASET_DIR
    splits = load_splits()
    for split_name, names in (("train", splits["train"]), ("val", splits["val"])):
        img_dir = root / "images" / split_name
        lbl_dir = root / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            src = IMAGES_DIR / f"{name}.jpg"
            dst = img_dir / f"{name}.jpg"
            if not dst.exists():
                os.symlink(src.resolve(), dst)
            trimap = load_trimap(name)
            pet_mask = (trimap == 1).astype(np.uint8)
            h, w = pet_mask.shape
            line = _mask_to_yolo_line(pet_mask, h, w)
            label_path = lbl_dir / f"{name}.txt"
            label_path.write_text(line + "\n" if line else "", encoding="utf-8")

    yaml_path = root / "pet.yaml"
    yaml_path.write_text(
        f"path: {root.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: pet\n",
        encoding="utf-8",
    )
    return yaml_path


def latest_yolo_checkpoint() -> Path | None:
    paths = sorted(CHECKPOINT_DIR.glob("yolo11s_seg_*.pt"))
    return paths[-1] if paths else None


def finetune_yolo(device: str, *, retrain: bool) -> tuple[YOLO, dict]:
    ckpt = latest_yolo_checkpoint()
    if ckpt and not retrain and not RETRAIN:
        meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
        return YOLO(str(ckpt)), meta

    yaml_path = prepare_yolo_dataset()
    model = YOLO(YOLO_WEIGHTS)
    run_dir = CACHE_DIR / "yolo_runs"
    run_dir.mkdir(exist_ok=True)
    dev = 0 if device.startswith("cuda") else "cpu"
    n_epochs = training_epochs()
    best_tmp = CACHE_DIR / "yolo_best_iou.pt"
    tracker = {"best_iou": -1.0, "val_iou": [], "val_dice": []}

    def on_fit_epoch_end(trainer) -> None:
        last = Path(trainer.save_dir) / "weights" / "last.pt"
        if not last.is_file():
            return
        vi, vd = _val_iou_dice_from_weights(last, device)
        tracker["val_iou"].append(vi)
        tracker["val_dice"].append(vd)
        if vi > tracker["best_iou"]:
            tracker["best_iou"] = vi
            shutil.copy2(last, best_tmp)

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    results = model.train(
        data=str(yaml_path),
        epochs=n_epochs,
        imgsz=TRAIN_SIZE,
        seed=42,
        device=dev,
        project=str(run_dir),
        name="finetune",
        exist_ok=True,
        verbose=True,
        optimizer=YOLO_OPTIMIZER,
        lr0=YOLO_LR,
        batch=YOLO_BATCH,
    )
    save_dir = Path(results.save_dir)
    fallback = save_dir / "weights" / "best.pt"
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    dest = CHECKPOINT_DIR / f"yolo11s_seg_{stamp}.pt"
    shutil.copy2(best_tmp if best_tmp.is_file() else fallback, dest)

    csv_path = save_dir / "results.csv"
    ultra_rows = []
    if csv_path.is_file():
        import pandas as pd

        ultra_rows = pd.read_csv(csv_path).to_dict(orient="records")
    best_epoch = int(np.argmax(tracker["val_iou"])) + 1 if tracker["val_iou"] else n_epochs
    total_sec = 0.0
    if ultra_rows:
        total_sec = float(ultra_rows[-1].get("time", 0))
    meta = {
        "checkpoint": dest.name,
        "weights_base": YOLO_WEIGHTS,
        "optimizer": YOLO_OPTIMIZER,
        "lr": YOLO_LR,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": YOLO_BATCH,
        "imgsz": TRAIN_SIZE,
        "epochs": n_epochs,
        "train_size": TRAIN_SIZE,
        "best_val_iou": tracker["best_iou"],
        "best_epoch": best_epoch,
        "total_train_seconds": total_sec,
        "note": "trimap=3 nie jest ignorowany w stracie YOLO (poligon tylko z trimap=1)",
        "history": {
            "ultralytics": ultra_rows,
            "val_iou": tracker["val_iou"],
            "val_dice": tracker["val_dice"],
        },
    }
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return YOLO(str(dest)), meta


def get_yolo_zs(device: str) -> YOLO:
    return YOLO(YOLO_WEIGHTS)


def get_yolo_finetuned(device: str) -> tuple[YOLO | None, Path | None]:
    path = latest_yolo_checkpoint()
    if path is None or RETRAIN:
        return None, None
    return YOLO(str(path)), path
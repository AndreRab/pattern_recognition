from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from petseg.config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    LR,
    OPTIMIZER,
    TRAIN_SIZE,
    WEIGHT_DECAY,
    get_device,
    load_splits,
    training_epochs,
)
from petseg.data import PetSegDataset
from petseg.data_io import load_image, load_trimap
from petseg.deeplab import deeplab_finetuned_prob, load_finetuned_deeplab, make_deeplab
from petseg.metrics import overlap_counts, scores_from_counts
from petseg.runtime import RETRAIN
from petseg.unet import build_unet, pick_decoder_channels, unet_prob
from petseg.unet_voc import (
    build_unet_convnext_voc,
    load_pretrained_voc_unet,
    unet_voc_binary_prob,
)


def _epoch_metrics_torch(model, names: list[str], device: torch.device, *, backend: str) -> tuple[float, float, float]:
    model.eval()
    counts = []
    correct = total = 0
    for name in names:
        image = load_image(name)
        trimap = load_trimap(name)
        if backend == "deeplab":
            prob = deeplab_finetuned_prob(image, model, device)
        elif backend == "unet_voc":
            prob = unet_voc_binary_prob(image, model, device)
        else:
            prob = unet_prob(image, model, device)
        mask = (prob >= 0.5).astype(np.uint8)
        counts.append(overlap_counts(mask, trimap))
        valid = trimap != 3
        gt = trimap == 1
        correct += int(np.count_nonzero(((mask == 1) == gt) & valid))
        total += int(np.count_nonzero(valid))
    iou, dice = scores_from_counts(np.array(counts))
    return float(iou.mean()), float(dice.mean()), correct / max(1, total)


def train_torch_segmenter(
    name: str,
    model: nn.Module,
    device: torch.device,
    *,
    extra_meta: dict | None = None,
) -> tuple[nn.Module, dict]:
    prefix = f"{name}_"
    paths = sorted(CHECKPOINT_DIR.glob(f"{prefix}*.pt"))
    if paths and not RETRAIN:
        path = paths[-1]
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        if name == "deeplab2cls":
            model = load_finetuned_deeplab(path, device)
        elif name == "unet_convnext_voc":
            from petseg.unet_voc import load_finetuned_convnext_voc

            model = load_finetuned_convnext_voc(path, device)
        else:
            from petseg.unet import load_finetuned_unet

            channels = tuple(meta.get("decoder_channels", pick_decoder_channels()))
            model = load_finetuned_unet(path, channels, device)
        print(f"Załadowano {path.name}")
        return model, meta

    splits = load_splits()
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    ckpt_path = CHECKPOINT_DIR / f"{prefix}{stamp}.pt"
    model = model.train().to(device)
    n_epochs = training_epochs()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    loader = DataLoader(
        PetSegDataset(splits["train"], train=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    history = {"train_loss": [], "val_iou": [], "val_dice": [], "val_acc": [], "epoch_seconds": []}
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    backend = (
        "deeplab"
        if name.startswith("deeplab")
        else "unet_voc"
        if name.startswith("unet_convnext")
        else "unet"
    )
    best_iou = -1.0
    best_state = None

    for epoch in range(n_epochs):
        t0 = time.perf_counter()
        model.train()
        losses = []
        for images, labels, _ in tqdm(loader, desc=f"{name} ep {epoch + 1}/{n_epochs}"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                out = model(images)
                logits = out["out"] if isinstance(out, dict) else out
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        val_iou, val_dice, val_acc = _epoch_metrics_torch(model, splits["val"], device, backend=backend)
        sec = time.perf_counter() - t0
        history["train_loss"].append(float(np.mean(losses)))
        history["val_iou"].append(val_iou)
        history["val_dice"].append(val_dice)
        history["val_acc"].append(val_acc)
        history["epoch_seconds"].append(sec)
        print(f"{name} ep {epoch + 1}: loss={history['train_loss'][-1]:.4f} val IoU={val_iou:.4f}")
        if val_iou > best_iou:
            best_iou = val_iou
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    torch.save(model.state_dict(), ckpt_path)
    best_epoch = int(np.argmax(history["val_iou"])) + 1 if history["val_iou"] else 1
    meta = {
        "checkpoint": ckpt_path.name,
        "optimizer": OPTIMIZER,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "epochs": n_epochs,
        "batch_size": BATCH_SIZE,
        "train_size": TRAIN_SIZE,
        "best_val_iou": best_iou,
        "best_epoch": best_epoch,
        "total_train_seconds": float(sum(history["epoch_seconds"])),
        "history": history,
        **(extra_meta or {}),
    }
    ckpt_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model, meta


def run_finetune(models: set[str], device_str: str) -> None:
    device = get_device(device_str)
    if "deeplab" in models:
        train_torch_segmenter("deeplab2cls", make_deeplab(2, device), device)
    if "unet" in models:
        channels = pick_decoder_channels()
        train_torch_segmenter("unet_mnv3", build_unet(channels, device), device, extra_meta={"decoder_channels": list(channels)})
    if "yolo" in models:
        from petseg.yolo import finetune_yolo

        finetune_yolo(device_str, retrain=RETRAIN)
    if "unet_voc" in models:

        def _convnext_ft_init() -> torch.nn.Module:
            voc = load_pretrained_voc_unet(device)
            model = build_unet_convnext_voc(2, device)
            voc_sd = voc.state_dict()
            model_sd = model.state_dict()
            for key, val in model_sd.items():
                if key in voc_sd and voc_sd[key].shape == val.shape:
                    model_sd[key] = voc_sd[key]
            model.load_state_dict(model_sd)
            return model

        train_torch_segmenter("unet_convnext_voc", _convnext_ft_init(), device)
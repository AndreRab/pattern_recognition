from __future__ import annotations

import json
from pathlib import Path
from random import Random

import cv2
import numpy as np

from petseg.config import HYBRID_PARAMS_PATH, VAL_TUNE_SAMPLE_SIZE, load_splits
from petseg.lab_a import refine_ensemble_mask, tune_segmentation


def hybrid_threshold(prob: np.ndarray, threshold: float) -> np.ndarray:
    return (prob >= threshold).astype(np.uint8)


def hybrid_morphology(mask: np.ndarray, close_radius_frac: float, max_hole_frac: float) -> np.ndarray:
    return refine_ensemble_mask(mask, close_radius_frac, max_hole_frac)


def hybrid_grabcut_from_mask(image_rgb: np.ndarray, init_mask: np.ndarray, band_px: int, iterations: int) -> np.ndarray:
    init_mask = (init_mask > 0).astype(np.uint8)
    if not np.any(init_mask):
        return init_mask

    height, width = image_rgb.shape[:2]
    band_px = max(1, band_px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_px + 1, 2 * band_px + 1))
    sure_fg = cv2.erode(init_mask, kernel)
    sure_bg_mask = cv2.dilate(init_mask, kernel)

    if not np.any(sure_fg):
        sure_fg = init_mask.copy()
        if not np.any(sure_fg):
            return init_mask
    background_sure = sure_bg_mask == 0
    if not np.any(background_sure):
        border = max(1, band_px)
        background_sure[:border, :] = True
        background_sure[-border:, :] = True
        background_sure[:, :border] = True
        background_sure[:, -border:] = True

    labels = np.full((height, width), cv2.GC_PR_BGD, dtype=np.uint8)
    labels[background_sure] = cv2.GC_BGD
    labels[sure_fg == 1] = cv2.GC_FGD
    labels[(init_mask == 1) & (sure_fg == 0)] = cv2.GC_PR_FGD

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.setRNGSeed(42)
    try:
        cv2.grabCut(image_bgr, labels, None, bg_model, fg_model, iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return init_mask
    return ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).astype(np.uint8)


def apply_hybrid_pipeline(
    image_rgb: np.ndarray,
    prob: np.ndarray,
    params: dict,
) -> np.ndarray:
    base = hybrid_threshold(prob, params["threshold"])
    base = hybrid_morphology(base, *params["morph"])
    band, iters = params["grabcut"]
    return hybrid_grabcut_from_mask(image_rgb, base, band, iters)


def load_hybrid_params() -> dict:
    if HYBRID_PARAMS_PATH.is_file():
        return json.loads(HYBRID_PARAMS_PATH.read_text(encoding="utf-8"))
    from petseg.config import CHECKPOINT_DIR

    for path in sorted(CHECKPOINT_DIR.glob("deeplab2cls_*.json"), reverse=True):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if "hybrid_params" in meta:
            data = {"deeplab": meta["hybrid_params"]}
            save_hybrid_params(data)
            return data
    return {}


def format_hybrid_params_md(params: dict) -> str:
    """Readable markdown for the notebook (section 2)."""
    labels = {"deeplab": "DeepLab", "yolo": "YOLO-seg", "unet": "U-Net"}
    lines = [
        "Dla każdej sieci osobno stroimy na **200** losowych zdjęciach z val ten sam pipeline:",
        "",
        "1. **Próg** na mapie P(pet)",
        "2. **Morfologia** — domknięcie szczelin i wypełnienie dziur (jak w ensemble z lab A)",
        "3. **GrabCut** inicjowany maską (pasmo niepewności + liczba iteracji)",
        "",
        "| Sieć | Próg | Zamknięcie (uł. min. boku) | Maks. dziura (uł. pow.) | Pasmo GrabCut [px] | Iteracje |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("deeplab", "yolo", "unet"):
        if key not in params:
            continue
        p = params[key]
        morph = p.get("morph", [0, 0])
        gc = p.get("grabcut", [0, 0])
        lines.append(
            f"| {labels.get(key, key)} | {p['threshold']} | {morph[0]} | {morph[1]} | {gc[0]} | {gc[1]} |"
        )
    lines.extend(["", "Szczegóły maszynowe: `results/hybrid_params.json`."])
    return "\n".join(lines) + "\n"


def save_hybrid_params(params: dict) -> None:
    from petseg.config import TABLES_DIR

    HYBRID_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    HYBRID_PARAMS_PATH.write_text(json.dumps(params, indent=2), encoding="utf-8")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "hybrid_params.md").write_text(format_hybrid_params_md(params), encoding="utf-8")


def tune_for_network(network_key: str, prob_fn, *, recompute: bool) -> dict:
    """Tune threshold, morphology, GrabCut for one network's prob map."""
    all_params = load_hybrid_params()
    if network_key in all_params and not recompute:
        return all_params[network_key]

    splits = load_splits()
    val_sample = Random(42).sample(splits["val"], k=min(VAL_TUNE_SAMPLE_SIZE, len(splits["val"])))
    thresholds = (0.35, 0.5, 0.65)

    def threshold_candidates(image):
        prob = prob_fn(image)
        for threshold in thresholds:
            yield hybrid_threshold(prob, threshold)

    best_threshold = tune_segmentation(
        val_sample, list(thresholds), threshold_candidates, ("Próg P(pet)",)
    )

    morph_configs = [(0.005, 0.001), (0.0075, 0.0025), (0.01, 0.005)]

    def morph_candidates(image):
        base = hybrid_threshold(prob_fn(image), best_threshold)
        for close_r, hole_r in morph_configs:
            yield hybrid_morphology(base, close_r, hole_r)

    best_morph = tune_segmentation(
        val_sample, morph_configs, morph_candidates,
        ("Promień domknięcia (ułamek min boku)", "Maks. dziura (ułamek powierzchni)"),
    )

    band_values = (3, 7, 11)
    gc_iters = (3, 5)

    def gc_candidates(image):
        base = hybrid_morphology(hybrid_threshold(prob_fn(image), best_threshold), *best_morph)
        for band in band_values:
            for it in gc_iters:
                yield hybrid_grabcut_from_mask(image, base, band, it)

    best_gc = tune_segmentation(
        val_sample,
        [(b, it) for b in band_values for it in gc_iters],
        gc_candidates,
        ("Szerokość pasa GrabCut [px]", "Iteracje"),
    )

    entry = {"threshold": best_threshold, "morph": list(best_morph), "grabcut": list(best_gc)}
    all_params[network_key] = entry
    save_hybrid_params(all_params)
    return entry
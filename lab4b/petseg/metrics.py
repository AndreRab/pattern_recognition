from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from petseg.config import CACHE_DIR
from petseg.runtime import RECOMPUTE


def overlap_counts(pred_pet: np.ndarray, trimap: np.ndarray) -> tuple[int, int, int]:
    pet = trimap == 1
    background = trimap == 2
    predicted = pred_pet == 1
    tp = int(np.count_nonzero(predicted & pet))
    fp = int(np.count_nonzero(predicted & background))
    fn = int(np.count_nonzero(~predicted & pet))
    return tp, fp, fn


def scores_from_counts(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    union = tp + fp + fn
    iou = np.divide(tp, union, out=np.ones_like(union, dtype=float), where=union > 0)
    dice = np.divide(2 * tp, union + tp, out=np.ones_like(union, dtype=float), where=union > 0)
    return iou, dice


def cache_path(method: str) -> Path:
    safe = "".join(ch if ch.isalnum() else "_" for ch in method).strip("_")
    return CACHE_DIR / f"{safe}.csv"


def load_cache(method: str) -> pd.DataFrame | None:
    path = cache_path(method)
    if RECOMPUTE or not path.is_file():
        return None
    return pd.read_csv(path)


def save_cache(method: str, rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame.to_csv(cache_path(method), index=False)
    return frame
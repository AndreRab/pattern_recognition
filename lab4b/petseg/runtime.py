from __future__ import annotations

import os

RETRAIN = False
RECOMPUTE = False
DEVICE_STR = "cuda:0"
EPOCHS_OVERRIDE: int | None = None


def apply_cli_flags(
    *,
    retrain: bool = False,
    recompute: bool = False,
    device: str = "cuda:0",
    epochs: int | None = None,
) -> None:
    global RETRAIN, RECOMPUTE, DEVICE_STR, EPOCHS_OVERRIDE
    RETRAIN = retrain or os.environ.get("RETRAIN", "").strip() in ("1", "true", "yes")
    RECOMPUTE = recompute or os.environ.get("RECOMPUTE", "").strip() in ("1", "true", "yes")
    DEVICE_STR = device or os.environ.get("CUDA_DEVICE", "0")
    if DEVICE_STR.isdigit():
        DEVICE_STR = f"cuda:{DEVICE_STR}"
    EPOCHS_OVERRIDE = epochs
from __future__ import annotations

from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from petseg.config import CHECKPOINT_DIR, IMAGENET_MEAN, IMAGENET_STD, TRAIN_SIZE
from petseg.runtime import RETRAIN

UNET_ENCODER = "tu-mobilenetv3_large_100"
DECODER_CANDIDATES = (
    (256, 128, 64, 32, 16),
    (384, 192, 96, 48, 24),
    (512, 256, 128, 64, 32),
)


def count_params_m(model: torch.nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def pick_decoder_channels(target_m: float = 11.0) -> tuple[int, ...]:
    best = DECODER_CANDIDATES[0]
    best_diff = float("inf")
    for channels in DECODER_CANDIDATES:
        model = smp.Unet(
            encoder_name=UNET_ENCODER,
            encoder_weights=None,
            in_channels=3,
            classes=2,
            decoder_channels=channels,
        )
        diff = abs(count_params_m(model) - target_m)
        if diff < best_diff:
            best_diff = diff
            best = channels
        del model
    return best


def build_unet_untrained(device: torch.device | None = None) -> smp.Unet:
    """Encoder ImageNet, random decoder/head (fixed seed)."""
    torch.manual_seed(42)
    return build_unet(pick_decoder_channels(), device)


def build_unet(decoder_channels: tuple[int, ...] | None = None, device: torch.device | None = None) -> smp.Unet:
    channels = decoder_channels or pick_decoder_channels()
    model = smp.Unet(
        encoder_name=UNET_ENCODER,
        encoder_weights=True,
        in_channels=3,
        classes=2,
        decoder_channels=channels,
    )
    if device:
        model = model.to(device)
    return model


def latest_unet_checkpoint() -> Path | None:
    paths = sorted(CHECKPOINT_DIR.glob("unet_mnv3_*.pt"))
    return paths[-1] if paths else None


def load_finetuned_unet(path: Path, decoder_channels: tuple[int, ...], device: torch.device) -> smp.Unet:
    model = build_unet(decoder_channels, device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def unet_prob(image_rgb: np.ndarray, model: smp.Unet, device: torch.device) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=device)[:, None, None]
    tensor = ((tensor.to(device) - mean) / std).unsqueeze(0)
    tensor = F.interpolate(tensor, size=(TRAIN_SIZE, TRAIN_SIZE), mode="bilinear", align_corners=False)
    with torch.inference_mode():
        logits = model(tensor)
    prob = torch.softmax(logits, dim=1)[0, 1]
    prob = F.interpolate(prob.unsqueeze(0).unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0, 0]
    return prob.cpu().numpy()


def get_finetuned_unet(device: torch.device) -> tuple[smp.Unet | None, Path | None, tuple[int, ...]]:
    path = latest_unet_checkpoint()
    if path is None:
        return None, None, pick_decoder_channels()
    import json

    meta_path = path.with_suffix(".json")
    channels = pick_decoder_channels()
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        channels = tuple(meta.get("decoder_channels", channels))
    if RETRAIN:
        return None, None, channels
    return load_finetuned_unet(path, channels, device), path, channels
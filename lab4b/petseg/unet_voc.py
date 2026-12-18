from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from petseg.config import (
    CHECKPOINT_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TRAIN_SIZE,
    VOC_UNET_WEIGHTS_CACHE,
)
from petseg.runtime import RETRAIN

UNET_VOC_ENCODER = "tu-convnext_tiny"
VOC_CLASS_CAT = 8
VOC_CLASS_DOG = 12
HF_REPO = "ilMassy/semseg-convnext-segformer-voc2012"
HF_WEIGHT_FILE = "ablation/resolution_384/convnext_unet_best.pt"


def ensure_voc_unet_weights() -> Path:
    if VOC_UNET_WEIGHTS_CACHE.is_file():
        return VOC_UNET_WEIGHTS_CACHE
    from huggingface_hub import hf_hub_download

    VOC_UNET_WEIGHTS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(repo_id=HF_REPO, filename=HF_WEIGHT_FILE)
    src = Path(downloaded)
    VOC_UNET_WEIGHTS_CACHE.write_bytes(src.read_bytes())
    return VOC_UNET_WEIGHTS_CACHE


def build_unet_convnext_voc(classes: int = 21, device: torch.device | None = None) -> smp.Unet:
    model = smp.Unet(
        encoder_name=UNET_VOC_ENCODER,
        encoder_weights=None,
        in_channels=3,
        classes=classes,
    )
    if device:
        model = model.to(device)
    return model


def _normalize_state_dict(raw: dict) -> dict[str, torch.Tensor]:
    if "model_state_dict" in raw:
        state = raw["model_state_dict"]
    elif "state_dict" in raw:
        state = raw["state_dict"]
    else:
        state = raw
    cleaned: dict[str, torch.Tensor] = {}
    for key, val in state.items():
        k = key
        for prefix in ("module.", "model."):
            if k.startswith(prefix):
                k = k[len(prefix) :]
        cleaned[k] = val
    return cleaned


def load_pretrained_voc_unet(device: torch.device) -> smp.Unet:
    path = ensure_voc_unet_weights()
    model = build_unet_convnext_voc(21, device)
    raw = torch.load(path, map_location=device, weights_only=True)
    state = _normalize_state_dict(raw if isinstance(raw, dict) else {})
    model.load_state_dict(state, strict=True)
    return model.eval()


def unet_voc_multiclass_prob(
    image_rgb: np.ndarray, model: smp.Unet, device: torch.device
) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=device)[:, None, None]
    tensor = ((tensor.to(device) - mean) / std).unsqueeze(0)
    tensor = F.interpolate(tensor, size=(TRAIN_SIZE, TRAIN_SIZE), mode="bilinear", align_corners=False)
    with torch.inference_mode():
        logits = model(tensor)
        prob = torch.softmax(logits, dim=1)
    prob = F.interpolate(prob, size=(height, width), mode="bilinear", align_corners=False)
    return prob[0].cpu().numpy()


def unet_voc_pet_prob(image_rgb: np.ndarray, model: smp.Unet, device: torch.device) -> np.ndarray:
    prob = unet_voc_multiclass_prob(image_rgb, model, device)
    return prob[VOC_CLASS_CAT] + prob[VOC_CLASS_DOG]


def unet_voc_binary_prob(image_rgb: np.ndarray, model: smp.Unet, device: torch.device) -> np.ndarray:
    """Fine-tuned 2-class U-Net (pet vs background)."""
    height, width = image_rgb.shape[:2]
    tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=device)[:, None, None]
    tensor = ((tensor.to(device) - mean) / std).unsqueeze(0)
    tensor = F.interpolate(tensor, size=(TRAIN_SIZE, TRAIN_SIZE), mode="bilinear", align_corners=False)
    with torch.inference_mode():
        logits = model(tensor)
    prob = torch.softmax(logits, dim=1)[0, 1]
    prob = F.interpolate(prob.unsqueeze(0).unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[
        0, 0
    ]
    return prob.cpu().numpy()


def latest_convnext_voc_checkpoint() -> Path | None:
    paths = sorted(CHECKPOINT_DIR.glob("unet_convnext_voc_*.pt"))
    return paths[-1] if paths else None


def load_finetuned_convnext_voc(path: Path, device: torch.device) -> smp.Unet:
    model = build_unet_convnext_voc(2, device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def get_voc_unet_zs(device: torch.device) -> smp.Unet | None:
    if RETRAIN:
        return None
    return load_pretrained_voc_unet(device)


def get_finetuned_convnext_voc(device: torch.device) -> tuple[smp.Unet | None, Path | None]:
    path = latest_convnext_voc_checkpoint()
    if path is None or RETRAIN:
        return None, None
    return load_finetuned_convnext_voc(path, device), path
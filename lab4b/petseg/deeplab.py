from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision.models.segmentation import (
    DeepLabV3_MobileNet_V3_Large_Weights,
    deeplabv3_mobilenet_v3_large,
)

from petseg.config import CHECKPOINT_DIR, IMAGENET_MEAN, IMAGENET_STD, TRAIN_SIZE
from petseg.runtime import RETRAIN

VOC_CAT, VOC_DOG = 8, 12
DEEPLAB_WEIGHTS = DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1


def deeplab_preprocess():
    return DEEPLAB_WEIGHTS.transforms()


def make_deeplab(num_classes: int = 21, device: torch.device | None = None) -> nn.Module:
    model = deeplabv3_mobilenet_v3_large(weights=DEEPLAB_WEIGHTS)
    if num_classes != 21:
        model.classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
        if model.aux_classifier is not None:
            model.aux_classifier[-1] = nn.Conv2d(10, num_classes, kernel_size=1)
    model.eval()
    return model.to(device) if device else model


def load_finetuned_deeplab(path: Path, device: torch.device) -> nn.Module:
    model = make_deeplab(2, device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def latest_deeplab_checkpoint() -> Path | None:
    paths = sorted(CHECKPOINT_DIR.glob("deeplab2cls_*.pt")) + sorted(CHECKPOINT_DIR.glob("deeplab_mnv3_*.pt"))
    return paths[-1] if paths else None


def deeplab_voc_pet_prob(
    image_rgb: np.ndarray,
    model: nn.Module,
    device: torch.device,
) -> np.ndarray:
    preprocess = deeplab_preprocess()
    height, width = image_rgb.shape[:2]
    tensor = preprocess(Image.fromarray(image_rgb)).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)["out"]
    if logits.shape[1] == 2:
        prob = torch.softmax(logits, dim=1)[0, 1]
    else:
        probs = torch.softmax(logits, dim=1)[0]
        prob = probs[VOC_CAT] + probs[VOC_DOG]
    prob = F.interpolate(prob.unsqueeze(0).unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0, 0]
    return prob.cpu().numpy()


def deeplab_finetuned_prob(image_rgb: np.ndarray, model: nn.Module, device: torch.device) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=device)[:, None, None]
    tensor = ((tensor.to(device) - mean) / std).unsqueeze(0)
    tensor = F.interpolate(tensor, size=(TRAIN_SIZE, TRAIN_SIZE), mode="bilinear", align_corners=False)
    with torch.inference_mode():
        logits = model(tensor)["out"]
    prob = torch.softmax(logits, dim=1)[0, 1]
    prob = F.interpolate(prob.unsqueeze(0).unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0, 0]
    return prob.cpu().numpy()


def get_deeplab_zs(device: torch.device) -> nn.Module:
    return make_deeplab(21, device)


def get_deeplab_finetuned(device: torch.device) -> tuple[nn.Module | None, Path | None]:
    path = latest_deeplab_checkpoint()
    if path is None or RETRAIN:
        return None, None
    return load_finetuned_deeplab(path, device), path
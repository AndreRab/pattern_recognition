from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from petseg.config import get_device
from petseg.deeplab import get_deeplab_finetuned, get_deeplab_zs
from petseg.hybrid import load_hybrid_params
from petseg.unet import build_unet_untrained, get_finetuned_unet
from petseg.unet_voc import get_finetuned_convnext_voc, get_voc_unet_zs
from petseg.yolo import get_yolo_finetuned, get_yolo_zs


@dataclass
class ModelsBundle:
    device: torch.device
    device_str: str
    deeplab_zs: nn.Module | None = None
    deeplab_ft: nn.Module | None = None
    unet_untrained: nn.Module | None = None
    unet_ft: nn.Module | None = None
    unet_decoder_channels: tuple[int, ...] = field(default_factory=tuple)
    unet_voc_zs: nn.Module | None = None
    unet_voc_ft: nn.Module | None = None
    yolo_zs: object | None = None
    yolo_ft: object | None = None
    hybrid_params: dict = field(default_factory=dict)

    @classmethod
    def load(cls, device_str: str, *, models: set[str]) -> ModelsBundle:
        device = get_device(device_str)
        bundle = cls(device=device, device_str=device_str, hybrid_params=load_hybrid_params())
        if "deeplab" in models:
            bundle.deeplab_zs = get_deeplab_zs(device)
            bundle.deeplab_ft, _ = get_deeplab_finetuned(device)
        if "unet" in models:
            bundle.unet_untrained = build_unet_untrained(device).eval()
            bundle.unet_ft, _, bundle.unet_decoder_channels = get_finetuned_unet(device)
        if "unet_voc" in models:
            bundle.unet_voc_zs = get_voc_unet_zs(device)
            bundle.unet_voc_ft, _ = get_finetuned_convnext_voc(device)
        if "yolo" in models:
            bundle.yolo_zs = get_yolo_zs(device_str)
            bundle.yolo_ft, _ = get_yolo_finetuned(device_str)
        return bundle
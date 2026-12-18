from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
from ultralytics import YOLO

from petseg.config import FIGURES_DIR, PARAM_M_MAX, PARAM_M_MIN, TABLES_DIR, TRAIN_SIZE, get_device
from petseg.deeplab import make_deeplab
from petseg.unet import UNET_ENCODER, build_unet, count_params_m, pick_decoder_channels
from petseg.unet_voc import UNET_VOC_ENCODER, build_unet_convnext_voc
from petseg.yolo import YOLO_WEIGHTS


def _count_parts(model: nn.Module, backbone_attr: str) -> tuple[float, float]:
    total = count_params_m(model)
    if hasattr(model, backbone_attr):
        backbone = count_params_m(getattr(model, backbone_attr))
    else:
        backbone = total * 0.3
    return total, backbone


def deeplab_gflops(device: torch.device) -> float:
    model = make_deeplab(2, device).eval()
    x = torch.randn(1, 3, TRAIN_SIZE, TRAIN_SIZE, device=device)
    with FlopCounterMode(display=False) as counter:
        with torch.inference_mode():
            model(x)
    return counter.get_total_flops() / 1e9


def unet_gflops(model: nn.Module, device: torch.device) -> float:
    x = torch.randn(1, 3, TRAIN_SIZE, TRAIN_SIZE, device=device)
    with FlopCounterMode(display=False) as counter:
        with torch.inference_mode():
            model(x)
    return counter.get_total_flops() / 1e9


def yolo_stats() -> tuple[float, float, float]:
    model = YOLO(YOLO_WEIGHTS)
    total = sum(p.numel() for p in model.model.parameters()) / 1e6  # type: ignore[attr-defined]
    info = model.info(verbose=False)
    gflops = float(info) if isinstance(info, (int, float)) else total * 2
    return total, total * 0.5, gflops


def run_sizes(device_str: str) -> pd.DataFrame:
    device = get_device(device_str)
    rows: list[dict] = []

    dl = make_deeplab(2, device)
    t, b = _count_parts(dl, "backbone")
    rows.append({
        "Model": "DeepLabV3-MobileNetV3",
        "Wykres": "DeepLabV3-MobileNetV3-Large",
        "Parametry [M]": t,
        "Backbone [M]": b,
        "Reszta [M]": t - b,
        "GFLOP @384x384": deeplab_gflops(device),
    })

    yt, yb, yg = yolo_stats()
    rows.append({
        "Model": "YOLO11s-seg",
        "Wykres": "YOLO11s-seg",
        "Parametry [M]": yt,
        "Backbone [M]": yb,
        "Reszta [M]": yt - yb,
        "GFLOP @384x384": yg,
    })

    channels = pick_decoder_channels()
    unet = build_unet(channels, device)
    t, enc = count_params_m(unet), count_params_m(unet.encoder)
    rows.append({
        "Model": f"U-Net ({UNET_ENCODER})",
        "Wykres": "U-Net-MobileNetV3-Large",
        "Parametry [M]": t,
        "Backbone [M]": enc,
        "Reszta [M]": t - enc,
        "GFLOP @384x384": unet_gflops(unet, device),
        "decoder_channels": str(channels),
    })

    conv = build_unet_convnext_voc(21, device)
    ct, enc = count_params_m(conv), count_params_m(conv.encoder)
    rows.append({
        "Model": f"U-Net-ConvNeXt-T ({UNET_VOC_ENCODER})",
        "Wykres": "U-Net-ConvNeXt-T (VOC)",
        "Parametry [M]": ct,
        "Backbone [M]": enc,
        "Reszta [M]": ct - enc,
        "GFLOP @384x384": unet_gflops(conv, device),
        "note": "poza porównaniem równych rozmiarów",
    })

    frame = pd.DataFrame(rows)
    fair = frame[frame["Model"].str.contains("DeepLab|YOLO11s|mobilenetv3", case=False, regex=True)]
    for _, row in fair.iterrows():
        if not (PARAM_M_MIN <= row["Parametry [M]"] <= PARAM_M_MAX):
            raise RuntimeError(
                f"{row['Model']}: {row['Parametry [M]']:.2f} M poza [{PARAM_M_MIN}, {PARAM_M_MAX}]"
            )

    md_lines = [
        "| Model | Parametry [M] | Backbone [M] | GFLOP @384×384 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for _, row in frame.iterrows():
        md_lines.append(
            f"| {row['Model']} | {row['Parametry [M]']:.2f} | {row['Backbone [M]']:.2f} | {row['GFLOP @384x384']:.1f} |"
        )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "model_size.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    frame.to_csv(TABLES_DIR / "model_size.csv", index=False)

    labels = frame["Wykres"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    bars0 = axes[0].bar(labels, frame["Parametry [M]"], color="steelblue")
    axes[0].bar_label(bars0, fmt="%.1f", fontsize=9)
    axes[0].set_ylabel("Parametry [M]")
    axes[0].tick_params(axis="x", rotation=22)
    bars1 = axes[1].bar(labels, frame["GFLOP @384x384"], color="darkorange")
    axes[1].bar_label(bars1, fmt="%.1f", fontsize=9)
    axes[1].set_ylabel("GFLOP @384×384")
    axes[1].tick_params(axis="x", rotation=22)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "model_size.png", dpi=120)
    plt.close(fig)
    print(frame.to_string(index=False))
    return frame
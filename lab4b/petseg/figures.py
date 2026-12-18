from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from petseg.config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    COMPARE_DEMO_NAMES,
    CROSS_COMPARE_NAMES,
    DEMO_NAMES,
    FIGURES_DIR,
    GROUP_ORDER,
    GROUP_TITLES,
    LR,
    OPTIMIZER,
    SEC5_COMPARE_FILES,
    FT_COMPARE_METHODS,
    SEC5_FT_COMPARE_FILE,
    SEC5_ZS_COMPARE_FILE,
    ZS_COMPARE_METHODS,
    compare_column_title,
    filter_compare_methods,
    TABLES_DIR,
    TRAINING_CHECKPOINT_SPECS,
    WEIGHT_DECAY,
    build_method_groups,
    build_method_order,
    load_splits,
    short_label,
)
from petseg.data_io import load_image, load_trimap
from petseg.hybrid import load_hybrid_params
from petseg.metrics import overlap_counts, scores_from_counts
from petseg.methods import build_methods
from petseg.models_bundle import ModelsBundle

matplotlib = __import__("matplotlib")
matplotlib.use("Agg")

COMPARE_COL_W = 2.15
ERROR_COLORS = {
    "TP": (0.12, 0.72, 0.32, 0.46),
    "FP": (0.93, 0.19, 0.20, 0.72),
    "FN": (0.10, 0.49, 1.0, 0.72),
}


def _save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _skip_method(bundle: ModelsBundle, method_key: str) -> bool:
    if "DeepLab fine-tuned" in method_key and bundle.deeplab_ft is None:
        return True
    if method_key == "U-Net-MNv3 bez FT" and bundle.unet_untrained is None:
        return True
    if method_key in ("U-Net fine-tuned", "U-Net fine-tuned + hybryda") and bundle.unet_ft is None:
        return True
    if method_key.startswith("U-Net-ConvNeXt") or "ConvNeXt-T hybryda" in method_key:
        if "fine-tuned" in method_key and bundle.unet_voc_ft is None:
            return True
        if "zero-shot" in method_key or "hybryda" in method_key:
            return bundle.unet_voc_zs is None
    if "YOLO-seg fine-tuned" in method_key and bundle.yolo_ft is None:
        return True
    if "YOLO" in method_key and bundle.yolo_zs is None:
        return True
    return False


def _trimap_gt_rgb(trimap: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*trimap.shape, 3), dtype=np.uint8)
    rgb[trimap == 1] = (255, 255, 255)
    rgb[trimap == 3] = (128, 128, 128)
    return rgb


def _error_overlay(mask: np.ndarray, trimap: np.ndarray) -> np.ndarray:
    o = np.zeros((*mask.shape, 4), dtype=np.float32)
    o[(mask == 1) & (trimap == 1)] = ERROR_COLORS["TP"]
    o[(mask == 1) & (trimap == 2)] = ERROR_COLORS["FP"]
    o[(mask == 0) & (trimap == 1)] = ERROR_COLORS["FN"]
    return o


def _param_m_for_prefix(prefix: str) -> float | None:
    csv_path = TABLES_DIR / "model_size.csv"
    if not csv_path.is_file():
        return None
    frame = pd.read_csv(csv_path)
    keys = {
        "deeplab2cls": "DeepLabV3-MobileNetV3",
        "unet_mnv3": "U-Net",
        "yolo11s_seg": "YOLO11s-seg",
        "unet_convnext_voc": "ConvNeXt",
    }
    needle = keys.get(prefix, "")
    for _, row in frame.iterrows():
        if needle in str(row["Model"]):
            return float(row["Parametry [M]"])
    return None


def plot_demo_zs(bundle: ModelsBundle) -> None:
    from petseg.deeplab import deeplab_voc_pet_prob
    from petseg.unet import unet_prob
    from petseg.unet_voc import unet_voc_pet_prob
    from petseg.yolo import yolo_pet_prob

    names = DEMO_NAMES[:6]
    col_titles = [
        "Obraz",
        "DeepLabV3 ZS",
        "YOLO11s-seg ZS",
        "U-Net-ConvNeXt-T ZS",
        "U-Net-MNv3 bez FT",
        "Maska GT",
    ]
    cols = len(col_titles)
    fig, axes = plt.subplots(len(names), cols, figsize=(2.4 * cols, 2.6 * len(names)))
    for row, name in enumerate(names):
        img = load_image(name)
        trimap = load_trimap(name)
        dl_prob = deeplab_voc_pet_prob(img, bundle.deeplab_zs, bundle.device)
        axes[row, 0].imshow(img)
        axes[row, 0].set_ylabel(name.replace("_", " "), fontsize=7, rotation=0, labelpad=42, va="center")
        axes[row, 1].imshow(dl_prob, cmap="magma", vmin=0, vmax=1)
        if bundle.yolo_zs:
            axes[row, 2].imshow(yolo_pet_prob(img, bundle.yolo_zs, bundle.device_str), cmap="magma", vmin=0, vmax=1)
        if bundle.unet_voc_zs:
            axes[row, 3].imshow(
                unet_voc_pet_prob(img, bundle.unet_voc_zs, bundle.device), cmap="magma", vmin=0, vmax=1
            )
        if bundle.unet_untrained:
            axes[row, 4].imshow(
                unet_prob(img, bundle.unet_untrained, bundle.device), cmap="magma", vmin=0, vmax=1
            )
        axes[row, 5].imshow(img)
        axes[row, 5].imshow(trimap == 1, alpha=0.35, cmap="Greens")
        for col, title in enumerate(col_titles):
            if row == 0:
                axes[row, col].set_title(title, fontsize=7)
            axes[row, col].axis("off")
    fig.suptitle(
        "Demo P(pet) (sekcja 1)\n"
        "Zero-shot: DeepLabV3-MobileNetV3-Large, YOLO11s-seg, U-Net-ConvNeXt-T (VOC). "
        "U-Net-MobileNetV3-Large bez FT = enkoder ImageNet, losowy dekoder.",
        fontsize=10,
    )
    _save(fig, "sec1_demo_zeroshot.png")


def _mark_best_epoch(ax, epochs: list[int], ious: list[float], dices: list[float]) -> int:
    best_i = int(np.argmax(ious))
    ep = epochs[best_i]
    ax.axvline(ep, color="#888888", linestyle="--", linewidth=1)
    ax.scatter([ep], [ious[best_i]], s=120, zorder=5, color="#4c72b0", edgecolors="k")
    ax.scatter([ep], [dices[best_i]], s=120, zorder=5, color="#55a868", edgecolors="k")
    ax.annotate(
        f"IoU {ious[best_i]:.3f}\nDice {dices[best_i]:.3f}",
        (ep, max(ious[best_i], dices[best_i])),
        textcoords="offset points",
        xytext=(8, -12),
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85),
    )
    return ep


def _fmt_sci(x) -> str:
    try:
        return f"{float(x):.0e}"
    except (TypeError, ValueError):
        return str(x)


def _best_epoch_from_meta(meta: dict) -> int | str:
    if meta.get("best_epoch") is not None:
        return int(meta["best_epoch"])
    hist = meta.get("history") or {}
    val_iou = hist.get("val_iou") or []
    if val_iou:
        return int(np.argmax(val_iou)) + 1
    return "?"


def _training_meta_panel(ax, meta: dict, prefix: str) -> None:
    ax.axis("off")
    params_m = _param_m_for_prefix(prefix)
    lr = meta.get("lr", LR)
    wd = meta.get("weight_decay", WEIGHT_DECAY)
    lines = [
        f"Optymalizator: {meta.get('optimizer', OPTIMIZER)}",
        f"Learning rate: {_fmt_sci(lr)}",
        f"Weight decay: {_fmt_sci(wd)}",
        f"Batch: {meta.get('batch_size', BATCH_SIZE)}",
        f"Epoki (plan): {meta.get('epochs', '?')}",
        f"Rozdzielczość: {meta.get('train_size', meta.get('imgsz', '?'))} px",
        f"Najlepsza epoka: {_best_epoch_from_meta(meta)}",
        f"Val IoU (best): {meta.get('best_val_iou', 0):.4f}",
    ]
    total = meta.get("total_train_seconds")
    if total:
        lines.append(f"Czas treningu: {float(total) / 60:.1f} min")
    if params_m is not None:
        lines.append(f"Parametry: {params_m:.1f} M")
    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=9, family="monospace")


def _load_training_meta(prefix: str) -> dict | None:
    paths = sorted(CHECKPOINT_DIR.glob(f"{prefix}_*.json"))
    if not paths:
        print(f"Brak meta treningu: {prefix}")
        return None
    meta = json.loads(paths[-1].read_text(encoding="utf-8"))
    hist = meta.get("history") or {}
    if prefix.startswith("yolo"):
        if not hist.get("val_iou"):
            print(f"Stary format meta YOLO ({paths[-1].name}) — pomijam wykres treningu")
            return None
    elif not hist.get("val_iou"):
        return None
    return meta


def plot_training_curves() -> None:
    rows_data: list[tuple[str, str, dict]] = []
    for prefix, title in TRAINING_CHECKPOINT_SPECS:
        meta = _load_training_meta(prefix)
        if meta:
            rows_data.append((prefix, title, meta))
    if not rows_data:
        return

    nrows = len(rows_data)
    fig, axes = plt.subplots(nrows, 3, figsize=(13, 3.2 * nrows), sharex="col")
    if nrows == 1:
        axes = np.array([axes])

    ce_losses: list[float] = []
    yolo_losses: list[float] = []
    all_ious: list[float] = []
    all_dices: list[float] = []

    for prefix, title, meta in rows_data:
        hist = meta["history"]
        if prefix.startswith("yolo"):
            yolo_losses.extend(float(r.get("train/seg_loss", 0)) for r in hist.get("ultralytics", []))
        else:
            ce_losses.extend(float(x) for x in hist.get("train_loss", []))
        all_ious.extend(float(x) for x in hist.get("val_iou", []))
        all_dices.extend(float(x) for x in hist.get("val_dice", []))

    y_ce = (0.0, max(ce_losses) * 1.05) if ce_losses else None
    y_yolo = (0.0, max(yolo_losses) * 1.05) if yolo_losses else None
    y_id = (min(all_ious + all_dices) * 0.98, min(1.0, max(all_ious + all_dices) * 1.02))

    for row, (prefix, title, meta) in enumerate(rows_data):
        hist = meta["history"]
        ax_loss, ax_val, ax_meta = axes[row]
        if prefix.startswith("yolo"):
            ultra = hist.get("ultralytics", [])
            val_iou = list(hist.get("val_iou", []))
            val_dice = list(hist.get("val_dice", []))
            epochs = list(range(1, len(val_iou) + 1))
            train_loss = [float(r.get("train/seg_loss", 0)) for r in ultra]
            val_loss = [float(r.get("val/seg_loss", 0)) for r in ultra]
            if train_loss:
                ax_loss.plot(epochs[: len(train_loss)], train_loss, marker="o", label="train")
            if val_loss:
                ax_loss.plot(epochs[: len(val_loss)], val_loss, marker="s", label="val")
            ax_loss.set_title(f"{title} · seg loss (inna funkcja straty)")
            ax_loss.legend(fontsize=7)
            if y_yolo:
                ax_loss.set_ylim(*y_yolo)
        else:
            epochs = list(range(1, len(hist["val_iou"]) + 1))
            ax_loss.plot(epochs, hist["train_loss"], marker="o")
            ax_loss.set_title(f"{title} · train loss (CE)")
            if y_ce and not prefix.startswith("yolo"):
                ax_loss.set_ylim(*y_ce)
        ax_val.plot(epochs, hist["val_iou"], marker="o", label="IoU")
        ax_val.plot(epochs, hist["val_dice"], marker="s", label="Dice")
        ax_val.set_ylim(*y_id)
        _mark_best_epoch(ax_val, epochs, hist["val_iou"], hist["val_dice"])
        if row == 0:
            ax_val.set_title("Walidacja · IoU i Dice (wspólna skala)")
            ax_val.legend(fontsize=8)
        else:
            ax_val.set_title(title)
        if row == nrows - 1:
            ax_loss.set_xlabel("Epoka")
            ax_val.set_xlabel("Epoka")
        _training_meta_panel(ax_meta, meta, prefix)

    fig.suptitle("Fine-tuning — krzywe treningu (sekcja 3)", fontsize=12)
    fig.tight_layout()
    _save(fig, "sec3_training.png")


def _plot_compare_grid(
    bundle: ModelsBundle,
    methods: dict,
    method_keys: list[str],
    *,
    filename: str,
    title: str,
    column_title=short_label,
    pet_names: tuple[str, ...] | list[str] = COMPARE_DEMO_NAMES,
) -> None:
    keys = [k for k in method_keys if not _skip_method(bundle, k)]
    if not keys:
        return
    pet_names = list(pet_names)
    cols = 2 + len(keys)
    fig, axes = plt.subplots(
        len(pet_names),
        cols,
        figsize=(COMPARE_COL_W * cols, 2.6 * len(pet_names)),
        squeeze=False,
    )
    legend_handles = [
        Patch(facecolor=ERROR_COLORS["TP"], label="TP"),
        Patch(facecolor=ERROR_COLORS["FP"], label="FP"),
        Patch(facecolor=ERROR_COLORS["FN"], label="FN"),
    ]
    for row, pet_name in enumerate(pet_names):
        img = load_image(pet_name)
        trimap = load_trimap(pet_name)
        axes[row, 0].imshow(img)
        label = pet_name.replace("_", " ")
        if row == 0:
            axes[row, 0].set_title("Obraz", fontsize=8)
        axes[row, 0].set_ylabel(label, fontsize=7, rotation=0, labelpad=48, va="center")
        axes[row, 1].imshow(_trimap_gt_rgb(trimap))
        if row == 0:
            axes[row, 1].set_title("Maska GT", fontsize=8)
        for col, mk in enumerate(keys, start=2):
            mask = methods[mk](img)
            axes[row, col].imshow(img)
            axes[row, col].imshow(_error_overlay(mask, trimap))
            iou, _ = scores_from_counts(np.array([overlap_counts(mask, trimap)]))
            axes[row, col].text(
                0.02,
                0.98,
                f"IoU {float(iou[0]):.2f}",
                transform=axes[row, col].transAxes,
                va="top",
                fontsize=7,
                color="white",
                bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55),
            )
            if row == 0:
                axes[row, col].set_title(column_title(mk), fontsize=7)
            axes[row, col].axis("off")
        for ax in axes[row, :2]:
            ax.axis("off")
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.subplots_adjust(bottom=0.08)
    _save(fig, filename)


def plot_sec5_cross_network(bundle: ModelsBundle, models: set[str]) -> None:
    hp = load_hybrid_params()
    methods = build_methods(bundle, build_method_order(hp))
    for method_keys, filename, title in (
        (
            ZS_COMPARE_METHODS,
            SEC5_ZS_COMPARE_FILE,
            "Porównanie · sieci zero-shot, przed fine-tuningiem (Oxford-IIIT Pet)",
        ),
        (
            FT_COMPARE_METHODS,
            SEC5_FT_COMPARE_FILE,
            "Porównanie · wszystkie sieci po fine-tuningu (Oxford-IIIT Pet)",
        ),
    ):
        _plot_compare_grid(
            bundle,
            methods,
            filter_compare_methods(method_keys, models),
            filename=filename,
            title=title,
            column_title=compare_column_title,
            pet_names=CROSS_COMPARE_NAMES,
        )


def plot_sec5_comparisons(bundle: ModelsBundle) -> None:
    hp = load_hybrid_params()
    groups = build_method_groups(hp)
    order = build_method_order(hp)
    methods = build_methods(bundle, order)
    for gkey in GROUP_ORDER:
        keys = [k for k in groups[gkey] if k in methods]
        _plot_compare_grid(
            bundle,
            methods,
            keys,
            filename=SEC5_COMPARE_FILES[gkey],
            title=f"Porównanie · {GROUP_TITLES[gkey]}",
        )


def run_figures(models: set[str], device_str: str) -> None:
    bundle = ModelsBundle.load(device_str, models=models)
    plot_demo_zs(bundle)
    plot_training_curves()
    if (TABLES_DIR / "test_metrics.csv").is_file():
        from petseg.perf_plots import run_perf_plots

        run_perf_plots()
        plot_sec5_comparisons(bundle)
        plot_sec5_cross_network(bundle, models)
    for stale in FIGURES_DIR.glob("sec3_train_*.png"):
        stale.unlink()
    for stale_name in (
        "sec4_iou.png",
        "timing_cpu.png",
        "timing_cuda.png",
        "sec5_comparison_demo.png",
        "sec5_classic_wins.png",
        "sec5_species_iou.png",
    ):
        path = FIGURES_DIR / stale_name
        if path.is_file():
            path.unlink()
    print(f"Figures → {FIGURES_DIR}")
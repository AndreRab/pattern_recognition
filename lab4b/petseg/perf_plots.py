from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from petseg.config import (
    FIGURES_DIR,
    GROUP_COLORS,
    GROUP_TITLES,
    NETWORK_PANEL_ORDER,
    PARETO_EXCLUDE_METHODS,
    TABLES_DIR,
    build_method_groups,
    display_name,
    method_group,
    short_label,
)
from petseg.hybrid import load_hybrid_params

matplotlib = __import__("matplotlib")
matplotlib.use("Agg")


def _shared_iou_ylim(metrics: pd.DataFrame, groups: dict[str, list[str]]) -> tuple[float, float]:
    ious: list[float] = []
    for gkey in NETWORK_PANEL_ORDER:
        for m in groups.get(gkey, []):
            if m in PARETO_EXCLUDE_METHODS:
                continue
            if m not in metrics["Metoda"].values:
                continue
            ious.append(float(metrics.set_index("Metoda").loc[m, "Średnie IoU"]))
    if not ious:
        return 0.8, 1.0
    lo = float(np.floor(min(ious) / 0.05) * 0.05)
    return max(0.0, lo), 1.0


def _pareto_front(times: np.ndarray, ious: np.ndarray) -> np.ndarray:
    order = np.argsort(times)
    best_iou = -1.0
    front: list[int] = []
    for idx in order:
        if ious[idx] > best_iou:
            front.append(int(idx))
            best_iou = ious[idx]
    return np.array(front, dtype=int)


def _write_pareto_md(path: Path, frame: pd.DataFrame, device_label: str) -> None:
    lines = [
        f"# Front Pareto ({device_label})",
        "",
        "| Metoda | Grupa | Czas [ms] | Średnie IoU |",
        "| --- | --- | ---: | ---: |",
    ]
    for _, row in frame.iterrows():
        lines.append(
            f"| {display_name(row['Metoda'])} | {row['Grupa']} | {row['Czas [ms]']:.1f} | {row['Średnie IoU']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_timing_panels(
    metrics: pd.DataFrame,
    groups: dict[str, list[str]],
    *,
    fname: str,
    mode: str,
    iou_ylim: tuple[float, float],
) -> None:
    panels = list(NETWORK_PANEL_ORDER)
    sharey = mode in ("cpu_gpu", "gpu", "gpu_iou")
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4), sharey=sharey)
    if len(panels) == 1:
        axes = [axes]
    for i, (ax, gkey) in enumerate(zip(axes, panels, strict=True)):
        methods = [m for m in groups.get(gkey, []) if m in metrics["Metoda"].values]
        if not methods:
            ax.set_visible(False)
            continue
        x = np.arange(len(methods))
        labels = [short_label(m) for m in methods]
        sub = metrics.set_index("Metoda").loc[methods]
        cpu_err = sub["Std CPU [ms]"] if "Std CPU [ms]" in sub.columns else None
        gpu_err = sub["Std CUDA [ms]"] if "Std CUDA [ms]" in sub.columns else None
        if mode == "cpu_gpu":
            ax.errorbar(x, sub["Czas CPU [ms]"], yerr=cpu_err, marker="o", capsize=3, label="CPU", color="#4c72b0")
            ax.errorbar(x, sub["Czas CUDA [ms]"], yerr=gpu_err, marker="s", capsize=3, label="GPU", color="#dd8452")
            if i == 0:
                ax.set_ylabel("Średni czas na obraz [ms] (± std)")
                ax.legend(fontsize=8)
        elif mode == "gpu":
            ax.errorbar(x, sub["Czas CUDA [ms]"], yerr=gpu_err, marker="s", capsize=3, color="#dd8452", label="GPU")
            if i == 0:
                ax.set_ylabel("Czas GPU [ms] (± std)")
        else:
            ax.errorbar(
                x, sub["Czas CUDA [ms]"], yerr=gpu_err, marker="s", capsize=3, color="#dd8452", label="Czas GPU"
            )
            if i == 0:
                ax.set_ylabel("Czas GPU [ms]", color="#dd8452")
                ax.tick_params(axis="y", labelcolor="#dd8452")
            ax2 = ax.twinx()
            ax2.plot(x, sub["Średnie IoU"], marker="^", color="#55a868", label="IoU")
            if i == len(panels) - 1:
                ax2.set_ylabel("Średnie IoU", color="#55a868")
                ax2.tick_params(axis="y", labelcolor="#55a868")
            ax2.set_ylim(*iou_ylim)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_title(GROUP_TITLES[gkey])
        ax.grid(True, alpha=0.25)
    titles = {
        "cpu_gpu": "Czas inferencji: CPU i GPU (bez metod lab A)",
        "gpu": "Czas inferencji na GPU",
        "gpu_iou": "GPU: czas vs średnie IoU (wspólna skala IoU)",
    }
    note = ""
    if mode == "gpu_iou" and PARETO_EXCLUDE_METHODS & set(metrics["Metoda"]):
        note = " · bez U-Net-MNv3 bez FT na osi IoU"
    fig.suptitle(titles[mode] + note, fontsize=12)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / fname, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _plot_pareto(
    metrics: pd.DataFrame,
    groups: dict[str, list[str]],
    *,
    device_col: str,
    fname: str,
    md_name: str,
    iou_ylim: tuple[float, float],
) -> None:
    network = metrics[~metrics["Metoda"].str.contains("lab A", regex=False)].copy()
    network = network[~network["Metoda"].isin(PARETO_EXCLUDE_METHODS)]
    times = network[device_col].to_numpy(dtype=float)
    ious = network["Średnie IoU"].to_numpy(dtype=float)
    names = network["Metoda"].tolist()
    groups_list = [method_group(m) for m in names]

    front_idx = _pareto_front(times, ious)
    front_df = network.iloc[front_idx].sort_values(device_col)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    panel_groups = list(NETWORK_PANEL_ORDER)
    for gkey in panel_groups:
        mask = [g == gkey for g in groups_list]
        if not any(mask):
            continue
        ax.scatter(
            times[mask],
            ious[mask],
            c=GROUP_COLORS[gkey],
            label=GROUP_TITLES[gkey],
            s=60,
            alpha=0.85,
            edgecolors="k",
            linewidths=0.4,
        )

    ft_times = [times[idx] for idx in front_idx]
    ft_ious = [ious[idx] for idx in front_idx]
    ax.plot(ft_times, ft_ious, color="#333333", linestyle="--", linewidth=1.2, label="Front Pareto")
    for idx in front_idx:
        ax.annotate(
            short_label(names[idx]),
            (times[idx], ious[idx]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
        )

    dev = "CPU" if "CPU" in device_col else "GPU"
    ax.set_xlabel(f"Czas {dev} [ms]")
    ax.set_ylabel("Średnie IoU (test)")
    ax.set_ylim(*iou_ylim)
    ax.set_title(f"Trade-off czas {dev} vs IoU (metody sieciowe)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / fname, dpi=120)
    plt.close(fig)

    out = front_df[["Metoda", device_col, "Średnie IoU"]].rename(columns={device_col: "Czas [ms]"})
    out.insert(1, "Grupa", [GROUP_TITLES[method_group(m)] for m in out["Metoda"]])
    _write_pareto_md(TABLES_DIR / md_name, out, dev)


def run_perf_plots(metrics_path: Path | None = None) -> None:
    metrics_path = metrics_path or (TABLES_DIR / "test_metrics.csv")
    if not metrics_path.is_file():
        print("Brak test_metrics.csv — pomijam perf_plots")
        return
    metrics = pd.read_csv(metrics_path)
    hp = load_hybrid_params()
    groups = build_method_groups(hp)
    iou_ylim = _shared_iou_ylim(metrics, groups)

    _plot_timing_panels(metrics, groups, fname="timing_lines_cpu_gpu.png", mode="cpu_gpu", iou_ylim=iou_ylim)
    _plot_timing_panels(metrics, groups, fname="timing_lines_gpu.png", mode="gpu", iou_ylim=iou_ylim)
    _plot_timing_panels(metrics, groups, fname="timing_gpu_vs_iou.png", mode="gpu_iou", iou_ylim=iou_ylim)
    _plot_pareto(
        metrics,
        groups,
        device_col="Czas CPU [ms]",
        fname="pareto_cpu.png",
        md_name="pareto_cpu.md",
        iou_ylim=iou_ylim,
    )
    _plot_pareto(
        metrics,
        groups,
        device_col="Czas CUDA [ms]",
        fname="pareto_gpu.png",
        md_name="pareto_gpu.md",
        iou_ylim=iou_ylim,
    )
    print(f"Perf plots → {FIGURES_DIR}")
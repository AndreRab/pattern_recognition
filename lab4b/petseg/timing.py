from __future__ import annotations

import json
import os
import time
from random import Random

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from petseg.config import (
    filter_method_order,
    FIGURES_DIR,
    LAB_A_CENTER_PCT,
    LAB_A_GC_ITER,
    LAB_A_K,
    LAB_A_MARGIN,
    LAB_A_RADIUS_PCT,
    LAB_A_SIGMA,
    STAGE_COLORS,
    STAGE_ORDER,
    TABLES_DIR,
    TIMING_REPEATS,
    TIMING_SAMPLE_SIZE,
    TIMING_WARMUP,
    build_method_order,
    get_device,
    load_splits,
)
from petseg.classical import encode_base_votes, ensure_ensemble, ensure_svm_weights, segment_ensemble_morph
from petseg.data_io import load_image
from petseg.deeplab import deeplab_finetuned_prob, deeplab_voc_pet_prob
from petseg.hybrid import apply_hybrid_pipeline, hybrid_morphology, hybrid_threshold, load_hybrid_params
from petseg.classical import segment_svm
from petseg.lab_a import refine_ensemble_mask, segment_grabcut, segment_kmeans, segment_watershed
from petseg.methods import build_methods
from petseg.models_bundle import ModelsBundle
from petseg.runtime import RECOMPUTE
from petseg.unet import unet_prob
from petseg.unet_voc import unet_voc_binary_prob, unet_voc_pet_prob
from petseg.yolo import yolo_pet_prob

TIMING_CACHE = TABLES_DIR / "timing_benchmark.json"


def set_thread_counts() -> int:
    n = os.cpu_count() or 1
    torch.set_num_threads(n)
    cv2.setNumThreads(n)
    return n


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_stage(device: torch.device, fn):
    sync_device(device)
    t0 = time.perf_counter()
    result = fn()
    sync_device(device)
    return (time.perf_counter() - t0) * 1000, result


def benchmark_method_stages(method_key: str, bundle: ModelsBundle, image) -> dict[str, float]:
    hp = load_hybrid_params()
    dl_p = hp.get("deeplab", {})
    yolo_p = hp.get("yolo", {})
    unet_p = hp.get("unet", {})
    unet_voc_p = hp.get("unet_voc", {})

    if method_key == "GrabCut (lab A)":
        ms, _ = time_stage(bundle.device, lambda: segment_grabcut(image, LAB_A_MARGIN, LAB_A_GC_ITER))
        return {"grabcut": ms}

    if method_key == "Ensemble ważony + morfo (lab A)":
        stages = {}
        ms, m_gc = time_stage(bundle.device, lambda: segment_grabcut(image, LAB_A_MARGIN, LAB_A_GC_ITER))
        stages["grabcut"] = ms
        ms, m_km = time_stage(bundle.device, lambda: segment_kmeans(image, LAB_A_K, LAB_A_CENTER_PCT / 100))
        stages["kmeans"] = ms
        ms, m_ws = time_stage(
            bundle.device, lambda: segment_watershed(image, LAB_A_RADIUS_PCT / 100, LAB_A_SIGMA)
        )
        stages["watershed"] = ms
        ms, m_svm = time_stage(bundle.device, lambda: segment_svm(image))
        stages["svm"] = ms

        def vote_morph():
            from petseg.classical import ensemble_lookup, vote_bits

            codes = np.stack([m_gc, m_km, m_ws, m_svm], axis=-1) @ vote_bits
            return refine_ensemble_mask(ensemble_lookup[codes])

        ms, _ = time_stage(bundle.device, vote_morph)
        stages["głosowanie+morfo"] = ms
        return stages

    if method_key == "DeepLab zero-shot":

        def net():
            return deeplab_voc_pet_prob(image, bundle.deeplab_zs, bundle.device)

        ms, _ = time_stage(bundle.device, net)
        return {"sieć (GPU)": ms}

    if method_key.startswith("Hybryda · DeepLab"):
        def net():
            return deeplab_voc_pet_prob(image, bundle.deeplab_zs, bundle.device)

        stages = {}
        ms, prob = time_stage(bundle.device, net)
        stages["sieć (GPU)"] = ms
        if "zero-shot)" in method_key and "próg" not in method_key and "morfologia" not in method_key:
            ms, _ = time_stage(bundle.device, lambda: hybrid_threshold(prob, 0.5))
            stages["próg"] = ms
        elif "próg" in method_key:
            ms, _ = time_stage(bundle.device, lambda: hybrid_threshold(prob, dl_p["threshold"]))
            stages["próg"] = ms
        elif "morfologia" in method_key and "GrabCut" not in method_key:
            ms, base = time_stage(bundle.device, lambda: hybrid_threshold(prob, dl_p["threshold"]))
            stages["próg"] = ms
            ms, _ = time_stage(bundle.device, lambda: hybrid_morphology(base, *dl_p["morph"]))
            stages["morfologia"] = ms
        else:
            ms, _ = time_stage(bundle.device, lambda: apply_hybrid_pipeline(image, prob, dl_p))
            stages["hybrid"] = ms
            return {k: v for k, v in stages.items() if k != "hybrid"} or {"sieć (GPU)": ms}
        return stages

    if method_key == "YOLO-seg zero-shot" and bundle.yolo_zs:

        def net():
            return yolo_pet_prob(image, bundle.yolo_zs, bundle.device_str)

        ms, _ = time_stage(bundle.device, net)
        return {"sieć (GPU)": ms}

    if method_key == "Hybryda · YOLO-seg hybryda (morfo + GrabCut)" and bundle.yolo_zs:
        stages = {}
        ms, prob = time_stage(bundle.device, lambda: yolo_pet_prob(image, bundle.yolo_zs, bundle.device_str))
        stages["sieć (GPU)"] = ms
        ms, _ = time_stage(bundle.device, lambda: apply_hybrid_pipeline(image, prob, yolo_p))
        stages["post"] = ms
        return stages

    if method_key == "U-Net-MNv3 bez FT" and bundle.unet_untrained:

        def net():
            return unet_prob(image, bundle.unet_untrained, bundle.device)

        ms, _ = time_stage(bundle.device, net)
        return {"sieć (GPU)": ms}

    if method_key == "U-Net-ConvNeXt-T zero-shot" and bundle.unet_voc_zs:

        def net():
            return unet_voc_pet_prob(image, bundle.unet_voc_zs, bundle.device)

        ms, _ = time_stage(bundle.device, net)
        return {"sieć (GPU)": ms}

    if method_key == "Hybryda · U-Net-ConvNeXt-T hybryda (morfo + GrabCut)" and bundle.unet_voc_zs:
        stages = {}
        ms, prob = time_stage(bundle.device, lambda: unet_voc_pet_prob(image, bundle.unet_voc_zs, bundle.device))
        stages["sieć (GPU)"] = ms
        ms, _ = time_stage(bundle.device, lambda: apply_hybrid_pipeline(image, prob, unet_voc_p))
        stages["post"] = ms
        return stages

    if "fine-tuned" in method_key and "hybryda" not in method_key:
        if "DeepLab" in method_key and bundle.deeplab_ft:
            fn = lambda: deeplab_finetuned_prob(image, bundle.deeplab_ft, bundle.device)
        elif method_key == "U-Net-ConvNeXt-T fine-tuned" and bundle.unet_voc_ft:
            fn = lambda: unet_voc_binary_prob(image, bundle.unet_voc_ft, bundle.device)
        elif method_key.startswith("U-Net") and bundle.unet_ft:
            fn = lambda: unet_prob(image, bundle.unet_ft, bundle.device)
        elif "YOLO" in method_key and bundle.yolo_ft:
            fn = lambda: yolo_pet_prob(image, bundle.yolo_ft, bundle.device_str)
        else:
            return {}
        ms, _ = time_stage(bundle.device, fn)
        return {"sieć (GPU)": ms}

    if "fine-tuned + hybryda" in method_key:
        if "DeepLab" in method_key and bundle.deeplab_ft:
            prob_fn = lambda: deeplab_finetuned_prob(image, bundle.deeplab_ft, bundle.device)
            params = dl_p
        elif method_key == "U-Net-ConvNeXt-T fine-tuned + hybryda" and bundle.unet_voc_ft:
            prob_fn = lambda: unet_voc_binary_prob(image, bundle.unet_voc_ft, bundle.device)
            params = unet_voc_p
        elif method_key.startswith("U-Net") and bundle.unet_ft:
            prob_fn = lambda: unet_prob(image, bundle.unet_ft, bundle.device)
            params = unet_p
        elif "YOLO" in method_key and bundle.yolo_ft:
            prob_fn = lambda: yolo_pet_prob(image, bundle.yolo_ft, bundle.device_str)
            params = yolo_p
        else:
            return {}
        stages = {}
        ms, prob = time_stage(bundle.device, prob_fn)
        stages["sieć (GPU)"] = ms
        ms, _ = time_stage(bundle.device, lambda: apply_hybrid_pipeline(image, prob, params))
        stages["post"] = ms
        return stages

    methods = build_methods(bundle)
    fn = methods.get(method_key)
    if fn is None:
        return {}
    ms, _ = time_stage(bundle.device, lambda: fn(image))
    return {"total": ms}


def run_timing_pass(
    models: set[str],
    device_str: str,
    label: str,
    *,
    only_methods: list[str] | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Each image is timed TIMING_REPEATS times; per-image means are then averaged over the sample.

    Returns (mean stage times, spread stats per method: std between images and mean std within an image).
    """
    bundle = ModelsBundle.load(device_str, models=models)
    ensure_svm_weights()
    ensure_ensemble()
    n_threads = set_thread_counts()
    device = bundle.device
    sample = Random(42).sample(load_splits()["test"], k=TIMING_SAMPLE_SIZE)
    hp = load_hybrid_params()
    order = filter_method_order(build_method_order(hp), models)
    if only_methods is not None:
        order = [m for m in order if m in only_methods]
    images = {name: load_image(name) for name in sample}

    mean_stages: dict[str, dict[str, float]] = {}
    spread: dict[str, dict[str, float]] = {}
    for method_key in order:
        bench = lambda img, mk=method_key: benchmark_method_stages(mk, bundle, img)
        for _ in range(TIMING_WARMUP):
            try:
                bench(images[sample[0]])
            except Exception:
                pass
        per_image_stages: dict[str, list[float]] = {}
        per_image_total: list[float] = []
        within_std: list[float] = []
        for name in tqdm(sample, desc=f"Czas {label} · {method_key}", leave=False):
            reps: list[dict[str, float]] = []
            for _ in range(TIMING_REPEATS):
                try:
                    reps.append(bench(images[name]))
                except Exception:
                    break
            if len(reps) < TIMING_REPEATS:
                continue
            totals = np.array([sum(r.values()) for r in reps])
            per_image_total.append(float(totals.mean()))
            within_std.append(float(totals.std(ddof=1)))
            for stage in reps[0]:
                per_image_stages.setdefault(stage, []).append(float(np.mean([r[stage] for r in reps])))
        if not per_image_total:
            continue
        mean_stages[method_key] = {stage: float(np.mean(v)) for stage, v in per_image_stages.items()}
        spread[method_key] = {
            "n_images": len(per_image_total),
            "repeats": TIMING_REPEATS,
            "std_between_images": float(np.std(per_image_total, ddof=1)),
            "sem": float(np.std(per_image_total, ddof=1) / np.sqrt(len(per_image_total))),
            "mean_std_within_image": float(np.mean(within_std)),
        }
    print(f"Timing {label}: device={device}, wątki={n_threads}, powtórzenia/zdjęcie={TIMING_REPEATS}")
    return mean_stages, spread


def save_timing_tables(cpu: dict, cuda: dict) -> None:
    hp = load_hybrid_params()
    order = build_method_order(hp)
    for label, data in (("CPU", cpu), ("CUDA", cuda)):
        totals = {m: sum(data.get(m, {}).values()) for m in order}
        df = pd.DataFrame([{"Metoda": m, "Łącznie [ms]": totals[m], **data.get(m, {})} for m in order])
        df.to_csv(TABLES_DIR / f"timing_{label.lower()}.csv", index=False)


def _is_lab_a(method: str) -> bool:
    return "lab A" in method


def run_timing(models: set[str], cuda_device: str) -> None:
    hp = load_hybrid_params()
    full_order = filter_method_order(build_method_order(hp), models)
    meta = {"sample": TIMING_SAMPLE_SIZE, "repeats": TIMING_REPEATS, "warmup": TIMING_WARMUP}
    cpu, cuda, cpu_spread, cuda_spread = {}, {}, {}, {}
    if TIMING_CACHE.is_file() and not RECOMPUTE:
        cached = json.loads(TIMING_CACHE.read_text(encoding="utf-8"))
        if cached.get("meta") == meta:
            cpu = dict(cached.get("cpu", {}))
            cuda = dict(cached.get("cuda", {}))
            cpu_spread = dict(cached.get("cpu_spread", {}))
            cuda_spread = dict(cached.get("cuda_spread", {}))
        else:
            print("Cache czasu z inną metodologią (brak powtórzeń) — pełny pomiar od nowa")

    missing_cpu = [m for m in full_order if m not in cpu]
    if missing_cpu:
        means, spread = run_timing_pass(models, "cpu", "CPU", only_methods=missing_cpu)
        cpu.update(means)
        cpu_spread.update(spread)
    # lab A methods never touch the GPU, so their CUDA-pass time equals the CPU measurement
    for m in full_order:
        if _is_lab_a(m) and m in cpu:
            cuda[m] = cpu[m]
            cuda_spread[m] = cpu_spread.get(m, {})
    missing_cuda = [m for m in full_order if m not in cuda]
    if missing_cuda:
        means, spread = run_timing_pass(models, cuda_device, "CUDA", only_methods=missing_cuda)
        cuda.update(means)
        cuda_spread.update(spread)
    TIMING_CACHE.write_text(
        json.dumps(
            {"meta": meta, "cpu": cpu, "cuda": cuda, "cpu_spread": cpu_spread, "cuda_spread": cuda_spread},
            indent=2,
        ),
        encoding="utf-8",
    )

    save_timing_tables(cpu, cuda)

    metrics_path = TABLES_DIR / "test_metrics.csv"
    if metrics_path.is_file():
        summary = pd.read_csv(metrics_path)
        cpu_totals = {m: sum(cpu.get(m, {}).values()) for m in cpu}
        cuda_totals = {m: sum(cuda.get(m, {}).values()) for m in cuda}
        if "Czas CPU [ms]" not in summary.columns:
            summary["Czas CPU [ms]"] = np.nan
            summary["Czas CUDA [ms]"] = np.nan
        for method, ms in cpu_totals.items():
            summary.loc[summary["Metoda"] == method, "Czas CPU [ms]"] = ms
        for method, ms in cuda_totals.items():
            summary.loc[summary["Metoda"] == method, "Czas CUDA [ms]"] = ms
        for col, spread in (("Std CPU [ms]", cpu_spread), ("Std CUDA [ms]", cuda_spread)):
            summary[col] = summary["Metoda"].map(
                {m: s.get("std_between_images") for m, s in spread.items()}
            )
        summary.to_csv(metrics_path, index=False)
        from petseg.perf_plots import run_perf_plots
        from petseg.tables_io import write_test_metrics_md

        write_test_metrics_md(summary)
        run_perf_plots(metrics_path)
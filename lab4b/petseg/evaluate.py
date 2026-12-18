from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

import cv2

from petseg.config import TABLES_DIR, build_method_order, filter_method_order, load_splits
from petseg.data_io import load_image, load_trimap
from petseg.hybrid import load_hybrid_params
from petseg.metrics import cache_path, load_cache, overlap_counts, save_cache, scores_from_counts
from petseg.methods import build_methods
from petseg.models_bundle import ModelsBundle


def evaluate_on_names(method_key: str, segment_fn, names: list[str]) -> pd.DataFrame:
    cached = load_cache(method_key)
    if cached is not None and set(cached["name"]) >= set(names):
        print(f"Cache hit: {method_key}")
        return cached

    rows: list[dict] = []
    done_names: set[str] = set()
    if cached is not None:
        rows = cached.to_dict("records")
        done_names = set(cached["name"])
    pending = [n for n in names if n not in done_names]

    opencv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)

    def process(name):
        image = load_image(name)
        trimap = load_trimap(name)
        t0 = time.perf_counter()
        try:
            mask = segment_fn(image)
        except Exception as exc:
            print(f"  pominięto {name}: {exc}", flush=True)
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        elapsed = time.perf_counter() - t0
        tp, fp, fn = overlap_counts(mask, trimap)
        return {"name": name, "tp": tp, "fp": fp, "fn": fn, "seconds": elapsed}

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for row in tqdm(pool.map(process, pending), total=len(pending), desc=method_key):
                rows.append(row)
    finally:
        cv2.setNumThreads(opencv_threads)
    return save_cache(method_key, rows)


def summary_in_method_order(frame: pd.DataFrame, method_order: list[str]) -> pd.DataFrame:
    ordered = frame.copy()
    ordered["Metoda"] = pd.Categorical(ordered["Metoda"], categories=method_order, ordered=True)
    return ordered.sort_values("Metoda").reset_index(drop=True)


def run_evaluate(models: set[str], device_str: str) -> pd.DataFrame:
    bundle = ModelsBundle.load(device_str, models=models)
    hp = load_hybrid_params()
    method_order = filter_method_order(build_method_order(hp), models)
    methods = build_methods(bundle, method_order)
    test_names = load_splits()["test"]
    summary_rows = []
    for method_key in method_order:
        if method_key not in methods:
            continue
        frame = evaluate_on_names(method_key, methods[method_key], test_names)
        counts = frame[["tp", "fp", "fn"]].to_numpy()
        iou, dice = scores_from_counts(counts)
        summary_rows.append({
            "Metoda": method_key,
            "Średnie IoU": float(iou.mean()),
            "Mediana IoU": float(np.median(iou)),
            "Średnie Dice": float(dice.mean()),
            "Mediana Dice": float(np.median(dice)),
        })
    new_summary = summary_in_method_order(pd.DataFrame(summary_rows), method_order)
    full_order = build_method_order(hp)
    metrics_path = TABLES_DIR / "test_metrics.csv"
    if metrics_path.is_file() and set(method_order) != set(full_order):
        old = pd.read_csv(metrics_path)
        old = old[~old["Metoda"].isin(method_order)]
        combined = pd.concat([old, new_summary], ignore_index=True)
        summary = summary_in_method_order(combined, full_order)
    else:
        summary = summary_in_method_order(new_summary, full_order)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(metrics_path, index=False)
    from petseg.tables_io import write_test_metrics_md

    write_test_metrics_md(summary)
    print(summary.to_string(index=False))
    return summary
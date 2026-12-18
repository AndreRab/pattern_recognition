from __future__ import annotations

import json
from random import Random

import numpy as np
from concurrent.futures import ThreadPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import cv2

from petseg.config import (
    CACHE_DIR,
    LAB_A_CENTER_PCT,
    LAB_A_GC_ITER,
    LAB_A_K,
    LAB_A_MARGIN,
    LAB_A_RADIUS_PCT,
    LAB_A_SIGMA,
    load_splits,
)
from petseg.data_io import load_image, load_trimap
from petseg.lab_a import (
    feature_sets,
    mask_from_scores,
    pixel_features,
    refine_ensemble_mask,
    segment_grabcut,
    segment_kmeans,
    segment_watershed,
)
from petseg.runtime import RECOMPUTE

SVM_CACHE = CACHE_DIR / "svm_lab_a.npz"
ENSEMBLE_CACHE = CACHE_DIR / "ensemble_lab_a.json"

vote_bits = np.array([1, 2, 4, 8], dtype=np.uint8)
vote_patterns = ((np.arange(16)[:, None] & vote_bits) != 0).astype(np.uint8)

best_svm_features, best_svm_c = "Lab + kształt i położenie + tekstura", 0.1
weights: np.ndarray | None = None
bias: np.ndarray | None = None
best_svm_index: int | None = None
ensemble_lookup: np.ndarray | None = None


def sample_training_pixels(name, seed):
    image = load_image(name)
    trimap = load_trimap(name)
    features = pixel_features(image)
    height, width, channels = features.shape
    labels = cv2.resize(trimap, (width, height), interpolation=cv2.INTER_NEAREST_EXACT).ravel()
    rng = np.random.default_rng(seed)
    selected = []
    for label in (1, 2):
        indices = np.flatnonzero(labels == label)
        selected.append(rng.choice(indices, min(48, len(indices)), replace=False))
    indices = np.concatenate(selected)
    return features.reshape(-1, channels)[indices], (labels[indices] == 1).astype(np.uint8)


def ensure_svm_weights() -> None:
    global weights, bias, best_svm_index
    if SVM_CACHE.is_file() and not RECOMPUTE:
        data = np.load(SVM_CACHE)
        weights = data["weights"]
        bias = data["bias"]
        best_svm_index = int(data["best_svm_index"])
        print("SVM: wczytano cache")
        return
    splits = load_splits()
    train_names = splits["train"]
    opencv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            samples = list(pool.map(sample_training_pixels, train_names, range(42, 42 + len(train_names))))
    finally:
        cv2.setNumThreads(opencv_threads)
    X_train = np.concatenate([features for features, _ in samples])
    y_train = np.concatenate([labels for _, labels in samples])
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    c_values = (0.0001, 0.001, 0.01, 0.1)
    svm_configurations = [(name, c) for name in feature_sets for c in c_values]
    weights_local = np.zeros((len(svm_configurations), X_train.shape[1]), dtype=np.float32)
    bias_local = np.empty(len(svm_configurations), dtype=np.float32)
    channels = feature_sets[best_svm_features]
    for index, (feature_set, c) in enumerate(svm_configurations):
        if feature_set != best_svm_features:
            continue
        model = LinearSVC(C=c, dual=False, max_iter=1000)
        model.fit(X_train_scaled[:, channels], y_train)
        weights_local[index, channels] = model.coef_[0] / scaler.scale_[list(channels)]
        bias_local[index] = model.intercept_[0] - weights_local[index] @ scaler.mean_
    best_svm_index = svm_configurations.index((best_svm_features, best_svm_c))
    weights = weights_local
    bias = bias_local
    np.savez_compressed(SVM_CACHE, weights=weights, bias=bias, best_svm_index=best_svm_index)
    print("SVM: wytrenowano i zapisano cache")


def segment_svm(image_rgb):
    assert weights is not None and bias is not None and best_svm_index is not None
    scores = pixel_features(image_rgb) @ weights[best_svm_index] + bias[best_svm_index]
    return mask_from_scores(scores, image_rgb.shape[:2])


def encode_base_votes(image):
    masks = (
        segment_grabcut(image, margin=LAB_A_MARGIN, iterations=LAB_A_GC_ITER),
        segment_kmeans(image, k=LAB_A_K, center_fraction=LAB_A_CENTER_PCT / 100),
        segment_watershed(image, seed_radius=LAB_A_RADIUS_PCT / 100, blur_sigma=LAB_A_SIGMA),
        segment_svm(image),
    )
    return np.stack(masks, axis=-1) @ vote_bits


def ensure_ensemble() -> None:
    global ensemble_lookup
    if ENSEMBLE_CACHE.is_file() and not RECOMPUTE:
        payload = json.loads(ENSEMBLE_CACHE.read_text(encoding="utf-8"))
        ensemble_lookup = np.array(payload["ensemble_lookup"], dtype=np.uint8)
        print("Ensemble: wczytano cache")
        return
    splits = load_splits()
    fit_names = Random(42).sample(splits["val"], k=100)

    def count_votes_by_class(name):
        image = load_image(name)
        trimap = load_trimap(name)
        codes = encode_base_votes(image)
        return np.stack([
            np.bincount(codes[trimap == label], minlength=len(vote_patterns))
            for label in (2, 1)
        ])

    opencv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            fit_counts = np.sum(list(pool.map(count_votes_by_class, fit_names)), axis=0)
    finally:
        cv2.setNumThreads(opencv_threads)

    ensemble_model = LogisticRegression()
    ensemble_model.fit(
        np.repeat(vote_patterns, 2, axis=0),
        np.tile([0, 1], len(vote_patterns)),
        sample_weight=fit_counts.T.ravel(),
    )
    ensemble_lookup = ensemble_model.predict(vote_patterns).astype(np.uint8)
    ENSEMBLE_CACHE.write_text(
        json.dumps({"ensemble_lookup": ensemble_lookup.tolist(), "fit_names": fit_names}),
        encoding="utf-8",
    )
    print("Ensemble: dopasowano na 100 zdj. walidacji")


def segment_ensemble_morph(image_rgb):
    assert ensemble_lookup is not None
    return refine_ensemble_mask(ensemble_lookup[encode_base_votes(image_rgb)])
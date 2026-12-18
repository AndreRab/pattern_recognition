"""Classical segmentation from lab A (copied logic, unchanged)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from petseg.data_io import load_image, load_trimap

color_channels = (0, 1, 2)
shape_channels = (3, 4, 5, 6, 7, 8)
texture_channels = tuple(range(9, 19))
feature_sets = {
    "Lab": color_channels,
    "Lab + kształt i położenie": color_channels + shape_channels,
    "Lab + tekstura": color_channels + texture_channels,
    "Lab + kształt i położenie + tekstura": color_channels + shape_channels + texture_channels,
}


def grabcut_masks(image_rgb, margin, iteration_counts):
    height, width = image_rgb.shape[:2]
    margin_x = max(1, round(margin * width))
    margin_y = max(1, round(margin * height))
    rectangle = (margin_x, margin_y, width - 2 * margin_x, height - 2 * margin_y)

    labels = np.zeros((height, width), dtype=np.uint8)
    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.setRNGSeed(42)

    completed = 0
    mode = cv2.GC_INIT_WITH_RECT
    for iterations in iteration_counts:
        cv2.grabCut(
            image_bgr, labels, rectangle, background_model, foreground_model,
            iterations - completed, mode,
        )
        foreground = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
        yield foreground.astype(np.uint8)
        completed = iterations
        mode = cv2.GC_EVAL


def segment_grabcut(image_rgb, margin=0.05, iterations=5):
    return next(grabcut_masks(image_rgb, margin, (iterations,)))


def kmeans_labels(image_rgb, k):
    lab = cv2.cvtColor(image_rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    pixels = lab.reshape(-1, 3)
    sample_indices = np.random.default_rng(42).choice(len(pixels), min(2048, len(pixels)), replace=False)
    criteria = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 20, 0.2)
    cv2.setRNGSeed(42)
    _, _, centers = cv2.kmeans(pixels[sample_indices], k, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
    _, labels = cv2.batchDistance(pixels, centers, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=1)
    return labels.reshape(image_rgb.shape[:2])


def kmeans_pet_mask(labels, k, center_fraction):
    height, width = labels.shape
    border_y, border_x = max(1, round(0.10 * height)), max(1, round(0.10 * width))
    inset_y = round((1 - center_fraction) * height / 2)
    inset_x = round((1 - center_fraction) * width / 2)
    center = labels[inset_y : height - inset_y, inset_x : width - inset_x]
    border = np.concatenate((
        labels[:border_y, :].ravel(), labels[-border_y:, :].ravel(),
        labels[border_y:-border_y, :border_x].ravel(),
        labels[border_y:-border_y, -border_x:].ravel(),
    ))
    center_share = np.bincount(center.ravel(), minlength=k) / center.size
    border_share = np.bincount(border, minlength=k) / border.size
    return (center_share > border_share)[labels].astype(np.uint8)


def segment_kmeans(image_rgb, k=5, center_fraction=0.55):
    return kmeans_pet_mask(kmeans_labels(image_rgb, k), k, center_fraction)


def segment_watershed(image_rgb, seed_radius=0.15, blur_sigma=1.5):
    height, width = image_rgb.shape[:2]
    band_y, band_x = max(2, round(0.08 * height)), max(2, round(0.08 * width))
    markers = np.ones((height, width), dtype=np.int32)
    markers[band_y:-band_y, band_x:-band_x] = 0

    axes = (max(1, round(seed_radius * width)), max(1, round(seed_radius * height)))
    cv2.ellipse(markers, (width // 2, height // 2), axes, 0, 0, 360, 2, thickness=-1)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    if blur_sigma > 0:
        image_bgr = cv2.GaussianBlur(image_bgr, (0, 0), sigmaX=blur_sigma)
    cv2.watershed(image_bgr, markers)
    return (markers == 2).astype(np.uint8)


def pixel_features(image_rgb):
    height, width = image_rgb.shape[:2]
    scale = min(1.0, 224 / max(height, width))
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image_rgb = cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)

    height, width = image_rgb.shape[:2]
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    x, y = np.meshgrid(
        np.linspace(-1, 1, width, dtype=np.float32),
        np.linspace(-1, 1, height, dtype=np.float32),
    )

    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    strength, angles = cv2.cartToPolar(grad_x, grad_y, angleInDegrees=True)
    orientation = (angles % 180 // 45).astype(np.uint8)
    gradient_hist = np.stack(
        [cv2.blur(strength * (orientation == index), (9, 9)) for index in range(4)],
        axis=-1,
    )
    gradient_hist /= gradient_hist.sum(axis=-1, keepdims=True) + 1e-6

    padded = cv2.copyMakeBorder(gray, 1, 1, 1, 1, cv2.BORDER_REFLECT_101)
    offsets = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    bits = np.stack([padded[row : row + height, col : col + width] >= gray for row, col in offsets])
    transitions = np.count_nonzero(bits != np.roll(bits, shift=1, axis=0), axis=0)
    lbp = np.where(transitions <= 2, np.count_nonzero(bits, axis=0), 9)
    texture = np.stack(
        [cv2.blur((lbp == index).astype(np.float32), (9, 9)) for index in range(10)],
        axis=-1,
    )

    return np.concatenate((lab, x[..., None], y[..., None], gradient_hist, texture), axis=-1)


def mask_from_scores(scores, original_shape):
    height, width = original_shape
    if scores.shape != original_shape:
        scores = cv2.resize(scores, (width, height), interpolation=cv2.INTER_LINEAR)
    return (scores >= 0).astype(np.uint8)


def refine_ensemble_mask(mask, close_radius_frac=0.0075, max_hole_frac=0.0025):
    height, width = mask.shape
    radius = max(1, round(close_radius_frac * min(height, width)))
    diameter = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    _, hole_labels, stats, _ = cv2.connectedComponentsWithStats(1 - closed, connectivity=8)
    border_labels = np.concatenate((hole_labels[0], hole_labels[-1], hole_labels[:, 0], hole_labels[:, -1]))
    max_hole_area = max(1, round(max_hole_frac * height * width))
    fill = stats[:, cv2.CC_STAT_AREA] <= max_hole_area
    fill[border_labels] = False
    fill[0] = False
    return closed | fill[hole_labels].astype(np.uint8)


def tune_segmentation(names, configurations, candidate_masks, parameter_headers):
    def score_image(name):
        image = load_image(name)
        trimap = load_trimap(name)
        pet = trimap == 1
        background = trimap == 2
        pet_pixels = np.count_nonzero(pet)
        scores = []
        for mask in candidate_masks(image):
            predicted_pet = mask == 1
            intersection = np.count_nonzero(predicted_pet & pet)
            union = pet_pixels + np.count_nonzero(predicted_pet & background)
            scores.append((
                intersection / union if union else 1.0,
                2 * intersection / (union + intersection) if union else 1.0,
            ))
        return scores

    print(f"Dobór parametrów · {len(names)} zdjęć, {len(configurations)} konfiguracji", flush=True)
    scores = []
    opencv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for done, image_scores in enumerate(pool.map(score_image, names), start=1):
                scores.append(image_scores)
                if done % 100 == 0 or done == len(names):
                    print(f"  {done}/{len(names)}", flush=True)
    finally:
        cv2.setNumThreads(opencv_threads)

    mean_scores = np.mean(scores, axis=0)
    ranking = sorted(zip(configurations, mean_scores), key=lambda row: (row[1][0], row[1][1]), reverse=True)
    best = ranking[0]
    print(f"  wybrano {best[0]} · IoU={best[1][0]:.4f} Dice={best[1][1]:.4f}")
    return ranking[0][0]
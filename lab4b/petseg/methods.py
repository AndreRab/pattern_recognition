from __future__ import annotations

from collections.abc import Callable

import numpy as np

from petseg.classical import encode_base_votes, ensure_ensemble, ensure_svm_weights, segment_ensemble_morph
from petseg.config import (
    LAB_A_GC_ITER,
    LAB_A_MARGIN,
    build_method_order,
    load_splits,
)
from petseg.deeplab import deeplab_finetuned_prob, deeplab_voc_pet_prob
from petseg.hybrid import apply_hybrid_pipeline, hybrid_morphology, hybrid_threshold, load_hybrid_params
from petseg.lab_a import segment_grabcut
from petseg.models_bundle import ModelsBundle
from petseg.unet import unet_prob
from petseg.unet_voc import unet_voc_binary_prob, unet_voc_pet_prob
from petseg.yolo import yolo_pet_prob


def _mask_from_prob(prob: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (prob >= threshold).astype(np.uint8)


def build_methods(bundle: ModelsBundle, method_order: list[str] | None = None) -> dict[str, Callable]:
    ensure_svm_weights()
    ensure_ensemble()
    hp = load_hybrid_params()
    dl_p = hp.get("deeplab", hp.get("deeplab_zs", {}))
    _default_hybrid = {
        "threshold": 0.5,
        "morph": dl_p.get("morph", [0.0075, 0.0025]),
        "grabcut": dl_p.get("grabcut", [5, 3]),
    }

    def _net_params(key: str) -> dict:
        p = hp.get(key, {})
        if p and "threshold" in p:
            return p
        return dict(_default_hybrid)

    yolo_p = _net_params("yolo")
    unet_p = _net_params("unet")
    unet_voc_p = _net_params("unet_voc")

    def dl_zs_prob(img):
        return deeplab_voc_pet_prob(img, bundle.deeplab_zs, bundle.device)

    def dl_ft_prob(img):
        assert bundle.deeplab_ft is not None
        return deeplab_finetuned_prob(img, bundle.deeplab_ft, bundle.device)

    def yolo_zs_prob(img):
        assert bundle.yolo_zs is not None
        return yolo_pet_prob(img, bundle.yolo_zs, bundle.device_str)

    def yolo_ft_prob(img):
        assert bundle.yolo_ft is not None
        return yolo_pet_prob(img, bundle.yolo_ft, bundle.device_str)

    def unet_ft_prob(img):
        assert bundle.unet_ft is not None
        return unet_prob(img, bundle.unet_ft, bundle.device)

    def unet_no_ft_prob(img):
        assert bundle.unet_untrained is not None
        return unet_prob(img, bundle.unet_untrained, bundle.device)

    def unet_voc_zs_prob(img):
        assert bundle.unet_voc_zs is not None
        return unet_voc_pet_prob(img, bundle.unet_voc_zs, bundle.device)

    def unet_voc_ft_prob(img):
        assert bundle.unet_voc_ft is not None
        return unet_voc_binary_prob(img, bundle.unet_voc_ft, bundle.device)

    bt = dl_p.get("threshold", 0.5)

    handlers: dict[str, Callable] = {
        "GrabCut (lab A)": lambda img: segment_grabcut(img, margin=LAB_A_MARGIN, iterations=LAB_A_GC_ITER),
        "Ensemble ważony + morfo (lab A)": segment_ensemble_morph,
        "DeepLab zero-shot": lambda img: _mask_from_prob(dl_zs_prob(img)),
        "Hybryda · DeepLab (zero-shot)": lambda img: _mask_from_prob(dl_zs_prob(img), 0.5),
        f"Hybryda · DeepLab próg {bt}": lambda img: hybrid_threshold(dl_zs_prob(img), bt),
        "Hybryda · DeepLab + morfologia": lambda img: hybrid_morphology(
            hybrid_threshold(dl_zs_prob(img), bt), *dl_p.get("morph", [0.0075, 0.0025])
        ),
        "Hybryda · DeepLab hybryda (morfo + GrabCut)": lambda img: apply_hybrid_pipeline(img, dl_zs_prob(img), dl_p),
        "YOLO-seg zero-shot": lambda img: _mask_from_prob(yolo_zs_prob(img)) if bundle.yolo_zs else np.zeros(img.shape[:2], np.uint8),
        "Hybryda · YOLO-seg hybryda (morfo + GrabCut)": lambda img: apply_hybrid_pipeline(img, yolo_zs_prob(img), yolo_p) if bundle.yolo_zs else np.zeros(img.shape[:2], np.uint8),
        "DeepLab fine-tuned": lambda img: _mask_from_prob(dl_ft_prob(img)) if bundle.deeplab_ft else np.zeros(img.shape[:2], np.uint8),
        "DeepLab fine-tuned + hybryda": lambda img: apply_hybrid_pipeline(img, dl_ft_prob(img), dl_p) if bundle.deeplab_ft else np.zeros(img.shape[:2], np.uint8),
        "U-Net-MNv3 bez FT": lambda img: _mask_from_prob(unet_no_ft_prob(img))
        if bundle.unet_untrained
        else np.zeros(img.shape[:2], np.uint8),
        "U-Net fine-tuned": lambda img: _mask_from_prob(unet_ft_prob(img)) if bundle.unet_ft else np.zeros(img.shape[:2], np.uint8),
        "U-Net fine-tuned + hybryda": lambda img: apply_hybrid_pipeline(img, unet_ft_prob(img), unet_p) if bundle.unet_ft else np.zeros(img.shape[:2], np.uint8),
        "U-Net-ConvNeXt-T zero-shot": lambda img: _mask_from_prob(unet_voc_zs_prob(img))
        if bundle.unet_voc_zs
        else np.zeros(img.shape[:2], np.uint8),
        "Hybryda · U-Net-ConvNeXt-T hybryda (morfo + GrabCut)": lambda img: apply_hybrid_pipeline(
            img, unet_voc_zs_prob(img), unet_voc_p
        )
        if bundle.unet_voc_zs
        else np.zeros(img.shape[:2], np.uint8),
        "U-Net-ConvNeXt-T fine-tuned": lambda img: _mask_from_prob(unet_voc_ft_prob(img))
        if bundle.unet_voc_ft
        else np.zeros(img.shape[:2], np.uint8),
        "U-Net-ConvNeXt-T fine-tuned + hybryda": lambda img: apply_hybrid_pipeline(img, unet_voc_ft_prob(img), unet_voc_p)
        if bundle.unet_voc_ft
        else np.zeros(img.shape[:2], np.uint8),
        "YOLO-seg fine-tuned": lambda img: _mask_from_prob(yolo_ft_prob(img)) if bundle.yolo_ft else np.zeros(img.shape[:2], np.uint8),
        "YOLO-seg fine-tuned + hybryda": lambda img: apply_hybrid_pipeline(img, yolo_ft_prob(img), yolo_p) if bundle.yolo_ft else np.zeros(img.shape[:2], np.uint8),
    }

    order = method_order or build_method_order(hp)
    return {key: handlers[key] for key in order if key in handlers}


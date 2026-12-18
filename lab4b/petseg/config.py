from __future__ import annotations

from pathlib import Path

import torch

LAB_DIR = Path(__file__).resolve().parents[1]
IMAGES_DIR = LAB_DIR / "images"
ANNOTATIONS_DIR = LAB_DIR / "annotations"
MASKS_DIR = ANNOTATIONS_DIR / "trimaps"
SPLIT_DIR = LAB_DIR.parent / "lab4a" / "splits"
CACHE_DIR = LAB_DIR / "cache"
CHECKPOINT_DIR = LAB_DIR / "checkpoints"
RESULTS_DIR = LAB_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
HYBRID_PARAMS_PATH = RESULTS_DIR / "hybrid_params.json"
YOLO_DATASET_DIR = CACHE_DIR / "yolo_dataset"
VOC_UNET_WEIGHTS_CACHE = CACHE_DIR / "convnext_unet_voc384.pt"

for path in (CACHE_DIR, CHECKPOINT_DIR, FIGURES_DIR, TABLES_DIR, RESULTS_DIR):
    path.mkdir(parents=True, exist_ok=True)

DEMO_NAMES = [
    "Russian_Blue_128",
    "Bombay_7",
    "Siamese_184",
    "Bengal_10",
    "Abyssinian_100",
    "miniature_pinscher_133",
]

COMPARE_DEMO_NAMES = DEMO_NAMES[:5]
# Siamese_184 jest w val, Bengal_10 w train: wyniki FT na nich są optymistyczne.
CROSS_COMPARE_NAMES = ("Siamese_184", "Bengal_10")

LAB_A_MARGIN, LAB_A_GC_ITER = 0.05, 5
LAB_A_K, LAB_A_CENTER_PCT = 7, 35
LAB_A_RADIUS_PCT, LAB_A_SIGMA = 20, 1.5

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TRAIN_SIZE = 384
EPOCHS = 10
BATCH_SIZE = 8
LR = 1e-4
WEIGHT_DECAY = 1e-4
OPTIMIZER = "AdamW"

TIMING_SAMPLE_SIZE = 50
TIMING_WARMUP = 3
TIMING_REPEATS = 15
VAL_TUNE_SAMPLE_SIZE = 200

PARAM_M_MIN = 9.0
PARAM_M_MAX = 13.0
FAIR_SIZE_MODELS = (
    "DeepLabV3-MobileNetV3-Large",
    "YOLO11s-seg",
    "U-Net-MobileNetV3-Large",
)

STAGE_ORDER = [
    "sieć (GPU)",
    "próg",
    "morfologia",
    "grabcut z maski",
    "grabcut",
    "kmeans",
    "watershed",
    "svm",
    "głosowanie+morfo",
]
STAGE_COLORS = {
    "sieć (GPU)": "#4c72b0",
    "próg": "#55a868",
    "morfologia": "#c44e52",
    "grabcut z maski": "#8172b3",
    "grabcut": "#ccb974",
    "kmeans": "#64b5cd",
    "watershed": "#8c8c8c",
    "svm": "#e17c05",
    "głosowanie+morfo": "#b47cc7",
}

GROUP_ORDER = ("lab_a", "deeplab", "yolo", "unet", "unet_voc")
GROUP_TITLES = {
    "lab_a": "Lab A",
    "deeplab": "DeepLabV3-MobileNetV3-Large",
    "yolo": "YOLO11s-seg",
    "unet": "U-Net-MobileNetV3-Large",
    "unet_voc": "U-Net-ConvNeXt-T (PASCAL VOC 2012)",
}
GROUP_COLORS = {
    "lab_a": "#8c8c8c",
    "deeplab": "#4c72b0",
    "yolo": "#c44e52",
    "unet": "#55a868",
    "unet_voc": "#8172b3",
}
SEC5_COMPARE_FILES = {
    "lab_a": "sec5_compare_lab_a.png",
    "deeplab": "sec5_compare_deeplab.png",
    "yolo": "sec5_compare_yolo.png",
    "unet": "sec5_compare_unet.png",
    "unet_voc": "sec5_compare_unet_voc.png",
}
SEC5_FT_COMPARE_FILE = "sec5_compare_finetuned.png"
FT_COMPARE_METHODS = (
    "DeepLab fine-tuned",
    "YOLO-seg fine-tuned",
    "U-Net fine-tuned",
    "U-Net-ConvNeXt-T fine-tuned",
)
SEC5_ZS_COMPARE_FILE = "sec5_compare_zeroshot.png"
ZS_COMPARE_METHODS = (
    "DeepLab zero-shot",
    "YOLO-seg zero-shot",
    "U-Net-ConvNeXt-T zero-shot",
)

NETWORK_PANEL_ORDER = ("deeplab", "yolo", "unet", "unet_voc")

DISPLAY_NAMES: dict[str, str] = {
    "GrabCut (lab A)": "GrabCut (lab A)",
    "Ensemble ważony + morfo (lab A)": "Ensemble ważony + morfo (lab A)",
    "DeepLab zero-shot": "DeepLabV3-MobileNetV3-Large · zero-shot",
    "Hybryda · DeepLab (zero-shot)": "DeepLabV3-MobileNetV3-Large · ZS próg stały 0.5",
    "DeepLab fine-tuned": "DeepLabV3-MobileNetV3-Large · fine-tuned",
    "DeepLab fine-tuned + hybryda": "DeepLabV3-MobileNetV3-Large · fine-tuned + hybryda",
    "YOLO-seg zero-shot": "YOLO11s-seg · zero-shot",
    "Hybryda · YOLO-seg hybryda (morfo + GrabCut)": "YOLO11s-seg · ZS + hybryda",
    "YOLO-seg fine-tuned": "YOLO11s-seg · fine-tuned",
    "YOLO-seg fine-tuned + hybryda": "YOLO11s-seg · fine-tuned + hybryda",
    "U-Net-MNv3 bez FT": "U-Net-MobileNetV3-Large · bez fine-tuningu (enk. ImageNet)",
    "U-Net fine-tuned": "U-Net-MobileNetV3-Large · fine-tuned",
    "U-Net fine-tuned + hybryda": "U-Net-MobileNetV3-Large · fine-tuned + hybryda",
    "U-Net-ConvNeXt-T zero-shot": "U-Net-ConvNeXt-T (VOC) · zero-shot",
    "Hybryda · U-Net-ConvNeXt-T hybryda (morfo + GrabCut)": "U-Net-ConvNeXt-T (VOC) · ZS + hybryda",
    "U-Net-ConvNeXt-T fine-tuned": "U-Net-ConvNeXt-T (VOC) · fine-tuned",
    "U-Net-ConvNeXt-T fine-tuned + hybryda": "U-Net-ConvNeXt-T (VOC) · fine-tuned + hybryda",
}

PARETO_EXCLUDE_METHODS = {"U-Net-MNv3 bez FT"}

TRAINING_CHECKPOINT_SPECS = (
    ("deeplab2cls", "DeepLabV3-MobileNetV3-Large"),
    ("yolo11s_seg", "YOLO11s-seg"),
    ("unet_mnv3", "U-Net-MobileNetV3-Large"),
    ("unet_convnext_voc", "U-Net-ConvNeXt-T (VOC)"),
)


def training_epochs() -> int:
    from petseg.runtime import EPOCHS_OVERRIDE

    return EPOCHS if EPOCHS_OVERRIDE is None else EPOCHS_OVERRIDE


def filter_compare_methods(method_keys: tuple[str, ...], models: set[str]) -> list[str]:
    out: list[str] = []
    for key in method_keys:
        if "YOLO" in key and "yolo" not in models:
            continue
        if key.startswith("U-Net-ConvNeXt") and "unet_voc" not in models:
            continue
        if key.startswith("U-Net") and "unet" not in models:
            continue
        if "DeepLab" in key and "deeplab" not in models:
            continue
        out.append(key)
    return out


def compare_column_title(method: str) -> str:
    name, _, variant = display_name(method).partition(" · ")
    return f"{name}\n({variant})" if variant else name


def display_name(method: str) -> str:
    if method in DISPLAY_NAMES:
        return DISPLAY_NAMES[method]
    if "Hybryda · DeepLab próg" in method:
        bt = method.split()[-1]
        return f"DeepLabV3-MobileNetV3-Large · ZS próg dostrojony ({bt})"
    return method


def get_device(device_str: str) -> torch.device:
    if device_str.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_str)
    return torch.device("cpu")


def load_splits() -> dict[str, list[str]]:
    splits = {
        name: (SPLIT_DIR / f"{name}.txt").read_text(encoding="utf-8").strip().split("\n")
        for name in ("train", "val", "test")
    }
    assert (len(splits["train"]), len(splits["val"]), len(splits["test"])) == (2944, 736, 3669)
    return splits


def filter_method_order(order: list[str], models: set[str]) -> list[str]:
    out: list[str] = []
    for name in order:
        if "YOLO" in name and "yolo" not in models:
            continue
        if name.startswith("U-Net-ConvNeXt") or "U-Net-ConvNeXt-T" in name or "ConvNeXt-T" in name:
            if "unet_voc" not in models:
                continue
        elif "U-Net" in name and "unet" not in models:
            continue
        if ("DeepLab" in name or "Hybryda · DeepLab" in name) and "deeplab" not in models:
            continue
        out.append(name)
    return out


def build_method_groups(hybrid_params: dict) -> dict[str, list[str]]:
    dl = hybrid_params.get("deeplab", {})
    bt = dl.get("threshold", 0.5)
    return {
        "lab_a": [
            "GrabCut (lab A)",
            "Ensemble ważony + morfo (lab A)",
        ],
        "deeplab": [
            "DeepLab zero-shot",
            "Hybryda · DeepLab (zero-shot)",
            f"Hybryda · DeepLab próg {bt}",
            "DeepLab fine-tuned",
            "DeepLab fine-tuned + hybryda",
        ],
        "yolo": [
            "YOLO-seg zero-shot",
            "Hybryda · YOLO-seg hybryda (morfo + GrabCut)",
            "YOLO-seg fine-tuned",
            "YOLO-seg fine-tuned + hybryda",
        ],
        "unet": [
            "U-Net-MNv3 bez FT",
            "U-Net fine-tuned",
            "U-Net fine-tuned + hybryda",
        ],
        "unet_voc": [
            "U-Net-ConvNeXt-T zero-shot",
            "Hybryda · U-Net-ConvNeXt-T hybryda (morfo + GrabCut)",
            "U-Net-ConvNeXt-T fine-tuned",
            "U-Net-ConvNeXt-T fine-tuned + hybryda",
        ],
    }


def build_method_order(hybrid_params: dict) -> list[str]:
    groups = build_method_groups(hybrid_params)
    return [m for key in GROUP_ORDER for m in groups[key]]


def method_group(method: str) -> str:
    if method.startswith("GrabCut") or method.startswith("Ensemble"):
        return "lab_a"
    if "ConvNeXt" in method or method.startswith("U-Net-ConvNeXt"):
        return "unet_voc"
    if "YOLO" in method:
        return "yolo"
    if "U-Net" in method or "U-Net-MNv3" in method:
        return "unet"
    if "DeepLab" in method or "Hybryda · DeepLab" in method:
        return "deeplab"
    return "lab_a"


def short_label(method: str) -> str:
    if method == "GrabCut (lab A)":
        return "GrabCut"
    if method.startswith("Ensemble"):
        return "Ensemble + morfo"
    if method == "U-Net-MNv3 bez FT":
        return "bez FT"
    if method == "DeepLab zero-shot":
        return "zero-shot"
    if method == "DeepLab fine-tuned":
        return "FT"
    if method == "DeepLab fine-tuned + hybryda":
        return "FT + hybryda"
    if method == "YOLO-seg zero-shot":
        return "zero-shot"
    if method == "YOLO-seg fine-tuned":
        return "FT"
    if method == "YOLO-seg fine-tuned + hybryda":
        return "FT + hybryda"
    if method == "U-Net fine-tuned":
        return "FT"
    if method == "U-Net fine-tuned + hybryda":
        return "FT + hybryda"
    if method == "U-Net-ConvNeXt-T zero-shot":
        return "zero-shot"
    if method == "U-Net-ConvNeXt-T fine-tuned":
        return "FT"
    if method == "U-Net-ConvNeXt-T fine-tuned + hybryda":
        return "FT + hybryda"
    if "Hybryda · DeepLab (zero-shot)" in method:
        return "ZS próg 0.5"
    if "Hybryda · DeepLab próg" in method:
        return "ZS próg"
    if "YOLO-seg hybryda" in method and "fine-tuned" not in method:
        return "ZS + hybryda"
    if "U-Net-ConvNeXt-T hybryda" in method:
        return "ZS + hybryda"
    return method[:22]
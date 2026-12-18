from __future__ import annotations

from petseg.deeplab import deeplab_voc_pet_prob, get_deeplab_zs
from petseg.hybrid import load_hybrid_params, save_hybrid_params, tune_for_network
from petseg.models_bundle import ModelsBundle
from petseg.runtime import RECOMPUTE
from petseg.unet import unet_prob
from petseg.unet_voc import unet_voc_binary_prob, unet_voc_pet_prob
from petseg.yolo import yolo_pet_prob


def run_tune(models: set[str], device_str: str) -> None:
    bundle = ModelsBundle.load(device_str, models=models)
    all_hp = load_hybrid_params()

    if "deeplab" in models:
        def prob_fn(img):
            return deeplab_voc_pet_prob(img, bundle.deeplab_zs, bundle.device)
        all_hp["deeplab"] = tune_for_network("deeplab", prob_fn, recompute=RECOMPUTE)

    if "yolo" in models and bundle.yolo_zs:
        def yolo_prob(img):
            return yolo_pet_prob(img, bundle.yolo_zs, bundle.device_str)
        all_hp["yolo"] = tune_for_network("yolo", yolo_prob, recompute=RECOMPUTE)

    if "unet" in models:
        if bundle.unet_ft is None:
            print("U-Net: pomijam tune hybrydy (brak fine-tuned checkpointu)")
        else:

            def unet_p(img):
                return unet_prob(img, bundle.unet_ft, bundle.device)

            all_hp["unet"] = tune_for_network("unet", unet_p, recompute=RECOMPUTE)

    if "unet_voc" in models and bundle.unet_voc_zs:

        def voc_zs_prob(img):
            return unet_voc_pet_prob(img, bundle.unet_voc_zs, bundle.device)

        all_hp["unet_voc"] = tune_for_network("unet_voc", voc_zs_prob, recompute=RECOMPUTE)

    if "unet_voc" in models and bundle.unet_voc_ft:

        def voc_ft_prob(img):
            return unet_voc_binary_prob(img, bundle.unet_voc_ft, bundle.device)

        all_hp["unet_voc"] = tune_for_network("unet_voc", voc_ft_prob, recompute=RECOMPUTE)

    save_hybrid_params(all_hp)
    print("Zapisano hybrid_params.json i hybrid_params.md")
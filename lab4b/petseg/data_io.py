from __future__ import annotations

import numpy as np
from PIL import Image

from petseg.config import IMAGES_DIR, MASKS_DIR


def load_image(name: str) -> np.ndarray:
    with Image.open(IMAGES_DIR / f"{name}.jpg") as image_file:
        return np.array(image_file.convert("RGB"))


def load_trimap(name: str) -> np.ndarray:
    with Image.open(MASKS_DIR / f"{name}.png") as mask_file:
        return np.array(mask_file)


def breed_name(pet_id: str) -> str:
    parts = pet_id.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else pet_id


def is_cat_breed(pet_id: str) -> bool:
    return breed_name(pet_id)[0].isupper()
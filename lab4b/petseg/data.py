from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from petseg.config import IMAGENET_MEAN, IMAGENET_STD, IMAGES_DIR, MASKS_DIR, TRAIN_SIZE
from petseg.data_io import load_image, load_trimap


class PetSegDataset(Dataset):
    def __init__(self, names: list[str], *, train: bool):
        self.names = names
        self.train = train

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int):
        name = self.names[index]
        image = load_image(name)
        trimap = load_trimap(name)
        image_t = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        label = np.zeros(trimap.shape, dtype=np.int64)
        label[trimap == 1] = 1
        label[trimap == 2] = 0
        label[trimap == 3] = 255
        label_t = torch.from_numpy(label)

        height, width = image_t.shape[1:]
        if self.train:
            scale = TRAIN_SIZE / min(height, width)
            new_h, new_w = round(height * scale), round(width * scale)
            image_t = F.interpolate(image_t.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False)[0]
            label_t = F.interpolate(
                label_t.unsqueeze(0).unsqueeze(0).float(), size=(new_h, new_w), mode="nearest"
            )[0, 0].long()
            pad_h = max(0, TRAIN_SIZE - new_h)
            pad_w = max(0, TRAIN_SIZE - new_w)
            if pad_h or pad_w:
                image_t = F.pad(image_t, (0, pad_w, 0, pad_h))
                label_t = F.pad(label_t, (0, pad_w, 0, pad_h), value=255)
            if torch.rand(()) < 0.5:
                image_t = torch.flip(image_t, dims=(2,))
                label_t = torch.flip(label_t, dims=(1,))
            top = torch.randint(0, max(1, image_t.shape[1] - TRAIN_SIZE + 1), ())
            left = torch.randint(0, max(1, image_t.shape[2] - TRAIN_SIZE + 1), ())
            image_t = image_t[:, top : top + TRAIN_SIZE, left : left + TRAIN_SIZE]
            label_t = label_t[top : top + TRAIN_SIZE, left : left + TRAIN_SIZE]
        else:
            image_t = F.interpolate(
                image_t.unsqueeze(0), size=(TRAIN_SIZE, TRAIN_SIZE), mode="bilinear", align_corners=False
            )[0]
            label_t = F.interpolate(
                label_t.unsqueeze(0).unsqueeze(0).float(), size=(TRAIN_SIZE, TRAIN_SIZE), mode="nearest"
            )[0, 0].long()

        mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
        std = torch.tensor(IMAGENET_STD)[:, None, None]
        image_t = (image_t - mean) / std
        return image_t, label_t, name


# Re-export loaders from thin module to avoid circular imports in lab_a tuning.
__all__ = ["PetSegDataset", "load_image", "load_trimap"]
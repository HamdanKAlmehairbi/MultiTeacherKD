"""CIFAR-100-C corruption benchmark loader (Hendrycks & Dietterich 2019).

The official release bundles all corruptions as .npy arrays of shape
(50000, 32, 32, 3) — 5 severities × 10000 images each, stacked. Labels come
from the original CIFAR-100 test set labels, tiled 5 times.

Download: https://zenodo.org/records/3555552 (CIFAR-100-C.tar, ~2.9 GB).
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.datasets.cifar100 import CIFAR100_MEAN, CIFAR100_STD

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
    "speckle_noise", "gaussian_blur", "spatter", "saturate",
]


class Cifar100C(Dataset):
    def __init__(self, root, corruption, severity, transform=None):
        assert 1 <= severity <= 5
        path = Path(root) / f"{corruption}.npy"
        labels_path = Path(root) / "labels.npy"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing. Download CIFAR-100-C from "
                "https://zenodo.org/records/3555552 and extract into <root>."
            )
        arr = np.load(path)  # (50000, 32, 32, 3) uint8
        labels = np.load(labels_path)  # (50000,)
        lo = (severity - 1) * 10000
        hi = severity * 10000
        self.images = arr[lo:hi]
        self.labels = labels[lo:hi]
        self.transform = transform or transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]  # (32, 32, 3) uint8
        return self.transform(img), int(self.labels[i])


def build_cifar100c_loader(root, corruption, severity, batch_size=256, num_workers=0):
    ds = Cifar100C(root, corruption, severity)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)

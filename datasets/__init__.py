"""
arcDiff dataset loaders and data transforms.

Supports CIFAR10, CelebA, LSUN, FFHQ. Transforms: rescaling, logit,
(de)quantization for diffusion training.

Based on DDIM (https://github.com/ermongroup/ddim):
  Song et al., "Denoising Diffusion Implicit Models", ICLR 2021.
"""

import os
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
from torch.utils.data import Subset
from torchvision.datasets import CIFAR10

from datasets.celeba import CelebA
from datasets.ffhq import FFHQ
from datasets.lsun import LSUN


class Dataset_Aug1(torch.utils.data.Dataset):
    """Generic image dataset from a folder (recursive glob)."""

    def __init__(self, root: str, transform, exts: tuple[str, ...] = ("jpg", "jpeg", "png")):
        super().__init__()
        self.folder = root
        self.paths = [p for ext in exts for p in Path(root).rglob(f"*.{ext}")]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        from PIL import Image

        path = self.paths[index]
        img = Image.open(path).convert("RGB")
        return self.transform(img), 0


class Crop:
    """Crop transform: Crop(x1, x2, y1, y2) crops with top=x1, left=y1, height=x2-x1, width=y2-y1."""

    def __init__(self, x1: int, x2: int, y1: int, y2: int):
        self.x1, self.x2, self.y1, self.y2 = x1, x2, y1, y2

    def __call__(self, img):
        return F.crop(img, self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(x1={self.x1}, x2={self.x2}, y1={self.y1}, y2={self.y2})"


def get_dataset(args, config) -> tuple:
    """
    Build train and test datasets from config.

    Args:
        args: Parsed args (unused for datasets, kept for API).
        config: Config with data.dataset, data.data_path, etc.

    Returns:
        (train_dataset, test_dataset). test_dataset may be None for FFHQ.
    """
    del args
    flip = config.data.random_flip
    size = config.data.image_size

    if not flip:
        tran_transform = test_transform = transforms.Compose(
            [transforms.Resize(size), transforms.ToTensor()]
        )
    else:
        tran_transform = transforms.Compose(
            [
                transforms.Resize(size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
            ]
        )
        test_transform = transforms.Compose([transforms.Resize(size), transforms.ToTensor()])

    base = os.path.join(config.data.data_path, "datasets")

    if config.data.dataset == "CIFAR10":
        dataset = CIFAR10(
            os.path.join(base, "cifar10"),
            train=True,
            download=True,
            transform=tran_transform,
        )
        test_dataset = CIFAR10(
            os.path.join(base, "cifar10_test"),
            train=False,
            download=True,
            transform=test_transform,
        )
        return dataset, test_dataset

    if config.data.dataset == "CELEBA":
        cx, cy = 89, 121
        x1, x2 = cy - 64, cy + 64
        y1, y2 = cx - 64, cx + 64
        crop = Crop(x1, x2, y1, y2)
        dataset = CelebA(
            root=os.path.join(base, "celeba"),
            split="train",
            transform=transforms.Compose(
                [crop, transforms.Resize(size)]
                + ([transforms.RandomHorizontalFlip()] if flip else [])
                + [transforms.ToTensor()]
            ),
            download=True,
        )
        test_dataset = CelebA(
            root=os.path.join(base, "celeba"),
            split="test",
            transform=transforms.Compose([crop, transforms.Resize(size), transforms.ToTensor()]),
            download=True,
        )
        return dataset, test_dataset

    if config.data.dataset == "LSUN":
        train_folder = f"{config.data.category}_train"
        val_folder = f"{config.data.category}_val"
        common = [
            transforms.Resize(size),
            transforms.CenterCrop(size),
        ]
        train_tf = common + ([transforms.RandomHorizontalFlip(p=0.5)] if flip else []) + [transforms.ToTensor()]
        dataset = LSUN(
            root=os.path.join(base, "lsun"),
            classes=[train_folder],
            transform=transforms.Compose(train_tf),
        )
        test_dataset = LSUN(
            root=os.path.join(base, "lsun"),
            classes=[val_folder],
            transform=transforms.Compose(common + [transforms.ToTensor()]),
        )
        return dataset, test_dataset

    if config.data.dataset == "FFHQ":
        dataset = FFHQ(
            path=os.path.join(base, "FFHQ"),
            transform=transforms.Compose(
                ([transforms.RandomHorizontalFlip(p=0.5)] if flip else []) + [transforms.ToTensor()]
            ),
            resolution=size,
        )
        n = len(dataset)
        indices = list(range(n))
        rng = np.random.RandomState(2019)
        rng.shuffle(indices)
        split_idx = int(n * 0.9)
        test_dataset = Subset(dataset, indices[split_idx:])
        dataset = Subset(dataset, indices[:split_idx])
        return dataset, test_dataset

    return None, None


def logit_transform(image: torch.Tensor, lam: float = 1e-6) -> torch.Tensor:
    """Logit transform for [0,1] -> unbounded."""
    image = lam + (1 - 2 * lam) * image
    return torch.log(image) - torch.log1p(-image)


def data_transform(config, X: torch.Tensor) -> torch.Tensor:
    """Transform data for diffusion (dequantization, rescaling, logit)."""
    if config.data.uniform_dequantization:
        X = X / 256.0 * 255.0 + torch.rand_like(X) / 256.0
    if config.data.gaussian_dequantization:
        X = X + torch.randn_like(X) * 0.01

    if config.data.rescaled:
        X = 2 * X - 1.0
    elif config.data.logit_transform:
        X = logit_transform(X)

    if hasattr(config, "image_mean"):
        return X - config.image_mean.to(X.device)[None, ...]
    return X


def inverse_data_transform(config, X: torch.Tensor) -> torch.Tensor:
    """Inverse of data_transform: back to [0, 1] images."""
    if hasattr(config, "image_mean"):
        X = X + config.image_mean.to(X.device)[None, ...]

    if config.data.logit_transform:
        X = torch.sigmoid(X)
    elif config.data.rescaled:
        X = (X + 1.0) / 2.0

    return torch.clamp(X, 0.0, 1.0)

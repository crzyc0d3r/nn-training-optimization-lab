"""Synthetic image data: seeded, downloads nothing, still learnable.

Each of the ``num_classes`` classes gets a fixed random prototype image; a
sample of class ``c`` is ``prototype[c] + noise``.  That gives optimizers a
real signal to descend (so convergence comparisons mean something) while the
whole dataset is generated deterministically from a seed in milliseconds.
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

IMAGE_SIZE = 32
CHANNELS = 3
NUM_CLASSES = 10


def make_synthetic(n: int, *, image_size: int = IMAGE_SIZE, channels: int = CHANNELS,
                   num_classes: int = NUM_CLASSES, noise: float = 0.6,
                   seed: int = 0, device: str = "cpu"):
    """Float32 images (n, C, H, W) and int64 labels (n,)."""
    g = torch.Generator().manual_seed(seed)
    protos = torch.randn(num_classes, channels, image_size, image_size, generator=g)
    y = torch.randint(0, num_classes, (n,), generator=g)
    x = protos[y] + noise * torch.randn(n, channels, image_size, image_size, generator=g)
    return x.to(device), y.to(device)


def make_synthetic_uint8(n: int, **kw):
    """Same data, quantised to uint8 [0, 255] -- like decoded image files."""
    x, y = make_synthetic(n, **kw)
    lo, hi = x.amin(), x.amax()
    x8 = ((x - lo) / (hi - lo) * 255.0).round().clamp(0, 255).to(torch.uint8)
    return x8, y


class SyntheticImageDataset(Dataset):
    """uint8 images + integer labels, shaped like a decoded-image pipeline.

    ``__getitem__`` does the per-item CPU work a real pipeline does
    (uint8 -> float32, scale, normalise).  ``extra_work`` adds that many
    additional elementwise passes to emulate heavier augmentation -- the knob
    the dataloader benchmark turns to show when workers start paying off.
    """

    MEAN = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    STD = torch.tensor([0.25, 0.25, 0.25]).view(3, 1, 1)

    def __init__(self, n: int, *, extra_work: int = 0, seed: int = 0):
        self.images, self.labels = make_synthetic_uint8(n, seed=seed)
        self.extra_work = extra_work

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, idx: int):
        img = self.images[idx].to(torch.float32).div_(255.0)
        img = (img - self.MEAN) / self.STD
        for _ in range(self.extra_work):
            img = img.mul(1.0001).add_(1e-4)  # stand-in for augmentation cost
        return img, int(self.labels[idx])

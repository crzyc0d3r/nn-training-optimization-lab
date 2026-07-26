"""Small deterministic CNN shared by every technique.

The model is intentionally plain -- Conv -> ReLU blocks, no BatchNorm, no
Dropout.  That is a deliberate choice, not laziness:

* no BatchNorm -> gradient accumulation is *exactly* equivalent to one large
  batch (batch statistics would break that equivalence), and
* no Dropout   -> activation-checkpoint recomputation is trivially
  deterministic, so gradients can be compared bit-for-bit-ish.

``features`` is an ``nn.Sequential`` so that
``torch.utils.checkpoint.checkpoint_sequential`` can split it into segments.
ReLUs are non-inplace on purpose: every activation owns its storage, which
keeps the saved-bytes memory proxy in harness.py honest.
"""
from __future__ import annotations

from torch import nn

from harness import set_seed


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=True)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x):
        return self.act(self.conv(x))


class SmallCNN(nn.Module):
    """Conv stack + adaptive pool + linear head for 3x32x32 inputs."""

    def __init__(self, in_channels: int = 3, num_classes: int = 10,
                 width: int = 32, depth: int = 4):
        super().__init__()
        blocks = [ConvBlock(in_channels, width)]
        for _ in range(depth - 1):
            blocks.append(ConvBlock(width, width))
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.head = nn.Linear(width * 4 * 4, num_classes)

    def classify(self, h):
        h = self.pool(h)
        return self.head(h.flatten(1))

    def forward(self, x, checkpoint_segments: int = 0):
        if checkpoint_segments > 0:
            from torch.utils.checkpoint import checkpoint_sequential
            h = checkpoint_sequential(self.features, checkpoint_segments, x,
                                      use_reentrant=False)
        else:
            h = self.features(x)
        return self.classify(h)


def make_model(width: int = 32, depth: int = 4, num_classes: int = 10,
               seed: int = 1234, device: str = "cpu") -> SmallCNN:
    """Seed first, then construct: two calls with the same seed produce
    bit-identical initial weights, which is what makes optimizer and
    precision comparisons fair."""
    set_seed(seed)
    return SmallCNN(width=width, depth=depth, num_classes=num_classes).to(device)


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

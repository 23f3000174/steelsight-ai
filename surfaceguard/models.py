"""Model definitions for SurfaceGuard.

Every model maps a batch of strips ``(B, 1, 128, 800)`` to

* segmentation logits ``(B, 4, 128, 800)``  -- one binary mask per defect class,
* presence logits ``(B, 4)``                 -- "is this defect anywhere in the strip?".

Two families are used:

* ``scratch`` -- a U-Net written from scratch (random init), 7.7 M parameters.
* ``effb4`` / ``mitb3`` -- ``segmentation_models_pytorch`` U-Nets with an
  EfficientNet-B4 or SegFormer MiT-B3 encoder (ImageNet pretrained during training).
"""

from __future__ import annotations

import torch
import torch.nn as nn

H, W = 128, 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]


class DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ScratchUNet(nn.Module):
    """Classic U-Net: 4 down-sampling stages (128x800 -> 8x50) and 4 up-sampling stages."""

    def __init__(self, base: int = 32, in_ch: int = 1, n_classes: int = 4):
        super().__init__()
        w = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList(DoubleConv(i, o) for i, o in zip([in_ch] + w[:-1], w))
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(nn.ConvTranspose2d(w[i], w[i - 1], 2, stride=2) for i in range(4, 0, -1))
        self.dec = nn.ModuleList(DoubleConv(w[i - 1] * 2, w[i - 1]) for i in range(4, 0, -1))
        self.head = nn.Conv2d(w[0], n_classes, 1)
        self.cls_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * w[4], n_classes))

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.enc):
            x = block(self.pool(x) if i else x)
            skips.append(x)
        cls = self.cls_head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], dim=1))
        for up, dec, skip in zip(self.up, self.dec, reversed(skips[:-1])):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x), cls


ENCODERS = {"effb4": "efficientnet-b4", "mitb3": "mit_b3", "effb3": "efficientnet-b3", "r34": "resnet34"}


def build_model(name: str, pretrained: bool = False):
    """Build an untrained network. ``pretrained`` only matters for transfer learning."""
    if name == "scratch":
        return ScratchUNet()
    if name not in ENCODERS:
        raise ValueError(f"unknown model {name!r}; expected one of {['scratch', *ENCODERS]}")
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name=ENCODERS[name],
        encoder_weights="imagenet" if pretrained else None,
        in_channels=1,
        classes=4,
        aux_params={"classes": 4, "dropout": 0.2},
    )

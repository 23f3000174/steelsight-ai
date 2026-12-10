#!/usr/bin/env python
"""Regenerate docs/demo.png: input strip vs. ensemble overlay for three sample strips."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surfaceguard import CLASSES, COLORS, SurfaceGuard, color_overlay  # noqa: E402
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)


def main() -> int:
    meta = json.loads((ROOT / "assets" / "samples.json").read_text())["samples"]
    picked = meta[:3]
    images = []
    for e in picked:
        img = np.array(Image.open(ROOT / "assets" / "samples" / e["file"]).convert("L"))
        images.append((e["image_id"], img))

    torch.set_num_threads(8)
    model = SurfaceGuard().warmup()
    out = model(torch.from_numpy(np.stack([i for _, i in images])), tta=True)

    fig, axes = plt.subplots(len(images), 2, figsize=(13, 2.15 * len(images)), dpi=170)
    for r, (image_id, img) in enumerate(images):
        masks = out["masks"][r]
        axes[r, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[r, 0].set_title(f"{image_id}  ·  input strip (128 x 800)", fontsize=9, loc="left")
        axes[r, 1].imshow(color_overlay(img, masks))
        found = ", ".join(c[-1].upper() for c in CLASSES if masks[CLASSES.index(c)].any()) or "none"
        axes[r, 1].set_title(f"prediction  ·  classes: {found}", fontsize=9, loc="left")
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)

    names = {"defect_a": "A", "defect_b": "B", "defect_c": "C", "defect_d": "D"}
    handles = [Patch(color=np.array(COLORS[c]) / 255, label=names[c]) for c in CLASSES]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("SurfaceGuard AI · B4 + MiT-B3 ensemble, flip TTA, tuned post-processing",
                 fontsize=11, y=1.0, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.99))
    path = DOCS / "demo.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    print(f"wrote {path}  ({path.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

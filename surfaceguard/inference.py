"""Inference, ensemble blending, post-processing and RLE helpers for SurfaceGuard.

The pipeline reproduces the final Kaggle recipe:

1. load the strip as grayscale ``uint8`` (H=128, W=800),
2. normalise to ``(x / 255 - 0.5) / 0.5``,
3. run each ensemble member on the identity view, a horizontal flip and a
   vertical flip, undo the flip on the mask probabilities and average,
4. round every probability to 1/255 steps (as in the notebook),
5. blend members (0.305 x EfficientNet-B4 + 0.695 x MiT-B3),
6. apply the per-class, hand-tuned ``threshold`` / presence ``gate`` / ``min_area``.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch

from .models import CLASSES, H, W, build_model

# Post-processing tuned on out-of-fit predictions (Kaggle Version 7 recipe).
FINAL_PARAMS = [
    {"thr": 0.20, "gate": 0.00, "min_area": 60},   # defect_a
    {"thr": 0.20, "gate": 0.00, "min_area": 300},  # defect_b
    {"thr": 0.30, "gate": 0.00, "min_area": 150},  # defect_c
    {"thr": 0.40, "gate": 0.10, "min_area": 150},  # defect_d
]

# Ensemble weights of the selected Kaggle submission.
BLEND = {"effb4": 0.30516491334067225, "mitb3": 0.6948350866593277}

DEFAULT_CKPT_DIR = Path(os.environ.get("SG_CKPT", "ckpt_final"))

# public Hugging Face *model* repository that hosts the trained checkpoints
WEIGHT_REPO = os.environ.get("SG_WEIGHT_REPO", "tayyab995/surfaceguard-weights")


def resolve_ckpt_dir(
    names: Iterable[str],
    ckpt_dir: Path | str | None = None,
    repo_id: str = WEIGHT_REPO,
    progress: Callable[[int, int, str], None] | None = None,
) -> Path:
    """Return a directory holding ``<name>.pt`` for every requested model.

    Weights that are not next to the app are downloaded once from the public Hugging Face
    repository into ``~/.cache/surfaceguard`` (handy on Streamlit Community Cloud, where the
    clone does not carry the 290 MB of checkpoints).
    """
    names = list(names)
    ckpt_dir = Path(ckpt_dir or DEFAULT_CKPT_DIR)
    if all((ckpt_dir / f"{name}.pt").exists() for name in names):
        return ckpt_dir

    cache = Path(os.environ.get("SG_CACHE", Path.home() / ".cache" / "surfaceguard")) / "ckpt_final"
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError:  # read-only home (some sandboxes): fall back to the temp directory
        cache = Path(tempfile.gettempdir()) / "surfaceguard" / "ckpt_final"
        cache.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "checkpoints are missing and huggingface_hub is not installed; "
            "run `python scripts/download_weights.py`"
        ) from exc

    for i, name in enumerate(names):
        dest = cache / f"{name}.pt"
        if dest.exists():
            continue
        if progress:
            progress(i, len(names), name)
        src = hf_hub_download(repo_id=repo_id, filename=f"ckpt_final/{name}.pt")
        shutil.copyfile(src, dest)
    if progress:
        progress(len(names), len(names), "done")
    return cache


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(name: str, ckpt_dir: Path | str = DEFAULT_CKPT_DIR, device=None):
    """Load one trained checkpoint (a full ``state_dict``) into its architecture."""
    path = Path(ckpt_dir) / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"missing checkpoint: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = build_model(name.split("_")[0], pretrained=False)
    net.load_state_dict(ck["model"])
    net.eval()
    device = device or get_device()
    return net.to(device)


def normalize(x_u8: torch.Tensor) -> torch.Tensor:
    """(B,H,W) or (B,1,H,W) uint8 -> (B,1,H,W) float in [-1, 1]."""
    if x_u8.dim() == 3:
        x_u8 = x_u8[:, None]
    return (x_u8.float() / 255 - 0.5) / 0.5


@torch.no_grad()
def predict_views(model, x_u8: torch.Tensor, tta: bool = True):
    """Flip-TTA prediction. Returns rounded mask probabilities (B,4,H,W) and presence (B,4)."""
    x = normalize(x_u8)
    flips = [None, 3, 2] if tta else [None]
    seg_sum = cls_sum = 0
    for flip in flips:
        inp = x if flip is None else x.flip(flip)
        logits, presence = model(inp)
        seg = logits.float().sigmoid()
        if flip is not None:
            seg = seg.flip(flip)
        seg_sum = seg_sum + seg
        cls_sum = cls_sum + presence.float().sigmoid()
    seg = seg_sum / len(flips)
    cls = cls_sum / len(flips)
    # the notebook rounds probabilities to 1/255 steps before blending
    return (seg * 255).round() / 255, (cls * 255).round() / 255


def postprocess(seg: torch.Tensor, cls: torch.Tensor, params: Sequence[dict] | None = None) -> torch.Tensor:
    """threshold + presence gate + minimum area -> boolean masks (B,4,H,W)."""
    params = params or FINAL_PARAMS
    out = torch.zeros(seg.shape, dtype=torch.bool)
    for c, p in enumerate(params):
        mask = seg[:, c] > p["thr"]
        keep = (cls[:, c] > p["gate"]) & (mask.sum((1, 2)) >= p["min_area"])
        out[:, c] = mask & keep[:, None, None]
    return out


class SurfaceGuard:
    """Holds the loaded ensemble and produces masks for one strip at a time."""

    def __init__(self, members: Iterable[str] | None = None, weights: dict | None = None,
                 ckpt_dir: Path | str = DEFAULT_CKPT_DIR, device=None):
        self.device = device or get_device()
        self.weights = dict(weights or BLEND)
        self.members = list(members or self.weights)
        self.nets = {m: load_checkpoint(m, ckpt_dir, self.device) for m in self.members}

    @torch.no_grad()
    def __call__(self, x_u8: torch.Tensor, tta: bool = True, params: Sequence[dict] | None = None):
        """x_u8: (B,H,W) uint8 -> dict with masks, probabilities and presence scores."""
        x_u8 = x_u8.to(self.device)
        seg_sum = cls_sum = 0.0
        total_w = 0.0
        for name in self.members:
            w = self.weights.get(name, 1.0)
            seg, cls = predict_views(self.nets[name], x_u8, tta)
            seg_sum = seg_sum + w * seg
            cls_sum = cls_sum + w * cls
            total_w += w
        seg = (seg_sum / total_w).float()
        cls = (cls_sum / total_w).float()
        masks = postprocess(seg, cls, params).cpu().numpy()
        return {
            "masks": masks,
            "seg_prob": seg.cpu().numpy(),
            "presence": cls.cpu().numpy(),
        }

    def warmup(self):
        """A tiny forward pass so the first real request is not slow."""
        with torch.no_grad():
            for net in self.nets.values():
                net(torch.zeros(1, 1, H, W, device=self.device))
        return self


# ---------------------------------------------------------------------------------------
# RLE helpers (1-based starts, column-major order -- the competition convention)
# ---------------------------------------------------------------------------------------
def rle_encode(mask: np.ndarray) -> str:
    flat = np.concatenate([[0], np.asarray(mask, np.uint8).ravel(order="F"), [0]])
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    if len(edges) == 0:
        return " "
    edges[1::2] -= edges[0::2]
    return " ".join(map(str, edges))


def rle_decode(rle: str) -> np.ndarray:
    flat = np.zeros(H * W, np.uint8)
    if isinstance(rle, str) and rle.strip():
        v = np.array(rle.split(), dtype=np.int64)
        for s, l in zip(v[0::2], v[1::2]):
            flat[s - 1 : s - 1 + l] = 1
    return flat.reshape((H, W), order="F")


# ---------------------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------------------
COLORS = {  # RGB
    "defect_a": (239, 71, 111),
    "defect_b": (6, 214, 160),
    "defect_c": (17, 138, 178),
    "defect_d": (255, 209, 102),
}


def to_rgb(image_u8: np.ndarray) -> np.ndarray:
    return np.repeat(np.asarray(image_u8, np.uint8)[:, :, None], 3, axis=2)


def color_overlay(image_u8: np.ndarray, masks: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend every predicted class on top of the strip in its own colour."""
    canvas = to_rgb(image_u8).astype(np.float32)
    for c, name in enumerate(CLASSES):
        m = masks[c].astype(bool)
        if m.any():
            canvas[m] = (1 - alpha) * canvas[m] + alpha * np.array(COLORS[name], np.float32)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def class_panel(image_u8: np.ndarray, mask: np.ndarray, name: str) -> np.ndarray:
    """Single-class highlight on a grey background (used for the per-class cards)."""
    grey = to_rgb(image_u8).astype(np.float32) * 0.35 + 40
    grey = np.clip(grey, 0, 255)
    m = np.asarray(mask, bool)
    if m.any():
        grey[m] = 0.35 * grey[m] + 0.65 * np.array(COLORS[name], np.float32)
    return np.clip(grey, 0, 255).astype(np.uint8)


def row_of(width: int = W) -> np.ndarray:
    """Thin helper used for the legend strip in the UI."""
    return np.full((6, width, 3), 235, np.uint8)

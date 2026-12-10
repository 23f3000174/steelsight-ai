"""SurfaceGuard: industrial surface defect segmentation."""

from .inference import (
    BLEND,
    CLASSES,
    FINAL_PARAMS,
    SurfaceGuard,
    class_panel,
    color_overlay,
    postprocess,
    predict_views,
    rle_decode,
    rle_encode,
)
from .models import H, W, ScratchUNet, build_model

__all__ = [
    "BLEND",
    "CLASSES",
    "FINAL_PARAMS",
    "SurfaceGuard",
    "class_panel",
    "color_overlay",
    "postprocess",
    "predict_views",
    "rle_decode",
    "rle_encode",
    "H",
    "W",
    "ScratchUNet",
    "build_model",
]

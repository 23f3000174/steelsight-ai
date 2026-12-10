"""SurfaceGuard AI -- Streamlit demo for industrial surface defect segmentation.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from surfaceguard import (
    CLASSES,
    FINAL_PARAMS,
    H,
    W,
    SurfaceGuard,
    class_panel,
    color_overlay,
    resolve_ckpt_dir,
    rle_encode,
)

ASSETS = Path(__file__).parent / "assets"
SAMPLES = ASSETS / "samples"
CKPT_DIR = Path(os.environ.get("SG_CKPT", Path(__file__).parent / "ckpt_final"))

PRESETS = {
    "Ensemble · EfficientNet-B4 + MiT-B3 (best)": (["effb4", "mitb3"], {"effb4": 0.30516491334067225, "mitb3": 0.6948350866593277}),
    "MiT-B3 alone · fastest strong model": (["mitb3"], {"mitb3": 1.0}),
    "EfficientNet-B4 alone": (["effb4"], {"effb4": 1.0}),
    "Custom U-Net (scratch baseline)": (["scratch"], {"scratch": 1.0}),
}
FRIENDLY = {"defect_a": "Defect A", "defect_b": "Defect B", "defect_c": "Defect C", "defect_d": "Defect D"}

st.set_page_config(page_title="SurfaceGuard AI · defect segmentation", page_icon="🔬", layout="wide")


# ---------------------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_predictor(members: tuple[str, ...], weights: tuple[tuple[str, float], ...]) -> SurfaceGuard:
    torch.set_num_threads(int(os.environ.get("SG_THREADS", max(1, min(4, os.cpu_count() or 1)))))
    ckpt_dir = resolve_ckpt_dir(members, CKPT_DIR)
    predictor = SurfaceGuard(members=list(members), weights=dict(weights), ckpt_dir=ckpt_dir)
    predictor.warmup()
    return predictor


def load_grayscale(data: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(data)).convert("L")
    arr = np.array(img)
    if arr.shape != (H, W):
        arr = np.array(img.resize((W, H), Image.BILINEAR))
    return arr.astype(np.uint8)


def mask_table(image_id: str, masks: np.ndarray, presence: np.ndarray, params) -> pd.DataFrame:
    rows = []
    for c, name in enumerate(CLASSES):
        rows.append({
            "ID": f"{image_id}_{c}",
            "image_id": image_id,
            "defect_type": name,
            "area_px": int(masks[c].sum()),
            "presence": round(float(presence[c]), 3),
            "threshold": params[c]["thr"],
            "mask_rle": rle_encode(masks[c]),
        })
    return pd.DataFrame(rows)


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------------------
st.sidebar.title("⚙️ Settings")
preset_name = st.sidebar.selectbox("Model", list(PRESETS), index=0)
members, weights = PRESETS[preset_name]

tta = st.sidebar.toggle(
    "Flip test-time augmentation",
    value=True,
    help="Average the identity, horizontal-flip and vertical-flip predictions. Slower but usually "
         "0.005-0.01 better Dice and much cleaner empty predictions.",
)

with st.sidebar.expander("Post-processing (advanced)"):
    st.caption("Per-class mask threshold, presence gate and minimum mask area. "
               "These are the values tuned for the final Kaggle submission.")
    params = []
    for c, name in enumerate(CLASSES):
        st.markdown(f"**{FRIENDLY[name]}**")
        thr = st.slider(f"threshold · {name}", 0.05, 0.85, float(FINAL_PARAMS[c]["thr"]), 0.05, key=f"thr{c}")
        gate = st.slider(f"presence gate · {name}", 0.0, 0.9, float(FINAL_PARAMS[c]["gate"]), 0.05, key=f"gate{c}")
        area = st.number_input(f"min area (px) · {name}", 0, 5000, int(FINAL_PARAMS[c]["min_area"]), 10, key=f"area{c}")
        params.append({"thr": thr, "gate": gate, "min_area": int(area)})

st.sidebar.markdown("---")
st.sidebar.caption(
    "CPU inference. The ensemble runs 2 models x 3 views per strip, so a prediction takes a few seconds."
)


# ---------------------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------------------
st.title("🔬 SurfaceGuard AI")
st.markdown(
    "Pixel-level defect segmentation for industrial steel strips. "
    "Two U-Nets — **EfficientNet-B4** and a **SegFormer MiT-B3** encoder — are blended after flip TTA and "
    "filtered per defect class. "
)
cols = st.columns(4)
cols[0].metric("Kaggle score", "0.7328", help="Leaderboard score of the selected submission (rank 83 / 1,429).")
cols[1].metric("Public leaderboard", "83 / 1,429", help="Snapshot taken for the project report.")
cols[2].metric("Strip size", f"{H} x {W}", help="Grayscale strips, 102,400 pixels each.")
cols[3].metric("Classes", "4", help="defect_a, defect_b, defect_c, defect_d.")

st.divider()

# ---------------------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------------------
sample_files = sorted(SAMPLES.glob("*.jpg")) if SAMPLES.exists() else []
tab_sample, tab_upload = st.tabs(["🧪 Try a sample strip", "📤 Upload your own image"])

with tab_sample:
    if sample_files:
        meta_path = ASSETS / "samples.json"
        if meta_path.exists():
            entries = json.loads(meta_path.read_text())["samples"]
        else:
            entries = [{"file": p.name, "image_id": p.stem, "label": p.stem, "note": ""} for p in sample_files]
        by_label = {e["label"]: e for e in entries}
        choice = st.radio("Sample", list(by_label), label_visibility="collapsed")
        entry = by_label[choice]
        sample_bytes = (SAMPLES / entry["file"]).read_bytes()
        image_name = entry["image_id"]
        if entry.get("note"):
            st.caption(f"`{image_name}` — {entry['note']}")
    else:
        st.info("No sample strips bundled. Use the upload tab.")
        sample_bytes, image_name = None, ""

with tab_upload:
    uploads = st.file_uploader(
        "Upload one or more strip images (JPG / PNG / BMP). They are resized to 128 x 800.",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
    )

source = "upload" if uploads else ("sample" if sample_bytes else None)

st.divider()

# ---------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------
def run_prediction(predictor: SurfaceGuard, images: list[tuple[str, np.ndarray]]):
    outputs = []
    for name, img in images:
        t0 = time.perf_counter()
        result = predictor(torch.from_numpy(img)[None], tta=tta, params=params)
        elapsed = time.perf_counter() - t0
        outputs.append((name, img, result, elapsed))
    return outputs


if source is None:
    st.info("Pick a sample strip or upload an image to run the model.")
    st.stop()

if source == "sample":
    items = [(image_name, load_grayscale(sample_bytes))]
else:
    items = [(Path(u.name).stem, load_grayscale(u.read())) for u in uploads]

try:
    needs_download = any(not (CKPT_DIR / f"{m}.pt").exists() for m in members)
    label = (
        "First run: downloading the model weights (~290 MB) and loading them…"
        if needs_download else "Loading the models…"
    )
    with st.spinner(label):
        predictor = get_predictor(tuple(members), tuple(weights.items()))
    with st.spinner("Running the ensemble…"):
        results = run_prediction(predictor, items)
except Exception as exc:  # keep the app alive and show the problem
    st.error(f"Inference failed: {exc}")
    st.stop()

name, img, result, elapsed = results[0]
masks = result["masks"][0]
presence = result["presence"][0]

# ---------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------
st.subheader("Prediction")
meta_cols = st.columns(4)
n_detected = int(masks.reshape(len(CLASSES), -1).any(1).sum())
area_px = int(masks.sum())
meta_cols[0].metric("Defect types found", f"{n_detected} / {len(CLASSES)}")
meta_cols[1].metric("Predicted defect pixels", f"{area_px:,}", help=f"{100 * area_px / (H * W):.2f}% of the strip")
meta_cols[2].metric("Inference time", f"{elapsed * 1000:.0f} ms" if elapsed < 1 else f"{elapsed:.1f} s")
meta_cols[3].metric("Model", preset_name.split(" · ")[0])

left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("**Input strip**")
    st.image(img, width="stretch", clamp=True)
    st.markdown("**Overlay** — each class in its own colour")
    st.image(color_overlay(img, masks), width="stretch")

with right:
    st.markdown("**Per-class decision**")
    for c, cls_name in enumerate(CLASSES):
        area = int(masks[c].sum())
        found = area > 0
        chip = f"🟢 {FRIENDLY[cls_name]}" if found else f"⚪ {FRIENDLY[cls_name]}"
        with st.container(border=True):
            a, b = st.columns([3, 2])
            a.markdown(f"### {chip}")
            a.caption("DEFECT DETECTED" if found else "no defect predicted")
            b.metric("presence", f"{presence[c]:.2f}")
            b.caption(f"{area:,} px" + (f" · {100 * area / (H * W):.2f}%" if found else ""))

st.markdown("**Masks by class**")
cols = st.columns(len(CLASSES))
for c, cls_name in enumerate(CLASSES):
    cols[c].image(class_panel(img, masks[c], cls_name), width="stretch",
                  caption=FRIENDLY[cls_name] + (" · detected" if masks[c].any() else " · empty"))

# ---------------------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------------------
st.subheader("Export")
table = mask_table(name, masks, presence, params)
st.dataframe(
    table.drop(columns=["mask_rle"]), width="stretch", hide_index=True,
)
st.caption("RLE strings use 1-based starts and column-major order (the competition format); "
           "an empty mask is a single space.")

down1, down2, down3 = st.columns(3)
down1.download_button(
    "⬇️ Prediction CSV (RLE)",
    table[["ID", "image_id", "defect_type", "mask_rle"]].to_csv(index=False),
    file_name=f"{name}_prediction.csv",
    mime="text/csv",
    width="stretch",
)
down2.download_button(
    "⬇️ Overlay PNG",
    png_bytes(color_overlay(img, masks)),
    file_name=f"{name}_overlay.png",
    mime="image/png",
    width="stretch",
)
binary = np.stack([masks[c].astype(np.uint8) * 255 for c in range(len(CLASSES))]).max(0)
down3.download_button(
    "⬇️ Binary mask PNG",
    png_bytes(binary),
    file_name=f"{name}_mask.png",
    mime="image/png",
    width="stretch",
)

if len(results) > 1:
    st.subheader("Batch results")
    rows = []
    for nm, _, res, dt in results:
        m = res["masks"][0]
        rows.append({
            "image": nm,
            "classes_found": int(m.reshape(len(CLASSES), -1).any(1).sum()),
            "defect_px": int(m.sum()),
            **{CLASSES[c]: int(m[c].sum()) for c in range(len(CLASSES))},
            "seconds": round(dt, 2),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    all_rows = pd.concat(
        [mask_table(nm, r["masks"][0], r["presence"][0], params) for nm, _, r, _ in results]
    )
    st.download_button(
        "⬇️ Download all predictions (CSV)",
        all_rows.to_csv(index=False),
        file_name="surfaceguard_predictions.csv",
        mime="text/csv",
    )

with st.expander("How it works"):
    st.markdown(
        f"""
**Input** — the strip is read as grayscale, resized to **128 x 800** and normalised to `(x/255 - 0.5)/0.5`.

**Models** — every network predicts 4 full-resolution mask logits and 4 presence logits:

| member | architecture | params | blend weight |
|---|---|---:|---:|
| `effb4` | U-Net + EfficientNet-B4 encoder (ImageNet) | 20.2 M | 0.305 |
| `mitb3` | U-Net + SegFormer MiT-B3 encoder (ImageNet) | 47.3 M | 0.695 |

**Flip TTA** — the identity, horizontal-flip and vertical-flip predictions are averaged (masks are flipped back
before averaging) and rounded to 1/255 steps, exactly as in the final notebook.

**Post-processing** — per class: `mask = prob > threshold`, kept only if `presence > gate` **and**
`mask.sum() >= min_area`; otherwise the class mask is emptied.

**Metric** — `0.7 x foreground Dice + 0.2 x false-positive score + 0.1 x empty-prediction accuracy`.

Trained on 11,393 strips (9,114 fit / 2,279 validation, image-level stratified split). See the README for the
full project report, training recipe and error analysis.
        """
    )

st.caption(
    "SurfaceGuard AI · Mohammad Tayyab (23f3000174) · IIT Madras BS, Deep Learning & Generative AI project · "
    "all four masks are independent sigmoids, so overlapping classes are allowed."
)

# 🔬 SurfaceGuard AI — industrial surface defect segmentation

Pixel-level defect detection for industrial steel strips. Given a 128 × 800 grayscale strip, the model
segments four defect classes (`defect_a`, `defect_b`, `defect_c`, `defect_d`), decides which classes are
actually present, and exports competition-format RLE masks.

| | |
|---|---|
| **Live app** | **https://23f3000174-surfaceguard-ai-app-c15lwn.streamlit.app** (Streamlit Community Cloud) |
| **Weights** | https://huggingface.co/tayyab995/surfaceguard-weights |
| **Kaggle score** | **0.73275** — rank **83 / 1,429** teams (`industrial-surface-defect-detection`) |
| **Task** | Multilabel semantic segmentation (4 independent sigmoid masks, overlaps allowed) |
| **Input** | 128 × 800 grayscale JPEG strip, 102,400 px |
| **Model** | EfficientNet-B4 U-Net ×0.305 + SegFormer MiT-B3 U-Net ×0.695, 67.6 M params, 3-view flip TTA |
| **Author** | Mohammad Tayyab (`23f3000174`), IIT Madras BS — Deep Learning & Generative AI project, Term 3 2026 |

[![SurfaceGuard AI on Streamlit Community Cloud](docs/app.png)](https://23f3000174-surfaceguard-ai-app-c15lwn.streamlit.app/)

*The deployed app: pick a sample strip or upload your own, get per-class masks, presence scores, pixel areas
and RLE exports.*

![SurfaceGuard predictions on three held-out test strips](docs/demo.png)

*Real predictions from this repository's code on three test strips: the input strip on the left, the
ensemble overlay on the right (A pink, B green, C blue, D yellow). Regenerate with
`python scripts/make_demo_figure.py`.*

---

## 1. What the app does

1. Read the strip as grayscale `uint8`, resize to **128 × 800**, normalise with `(x/255 − 0.5)/0.5`.
2. Run each ensemble member on the identity view, a horizontal flip and a vertical flip, undo the flip on the
   mask probabilities and average — then round every probability to 1/255 steps (as in the final notebook).
3. Blend the members: `0.305 × B4 + 0.695 × MiT-B3`, for masks **and** presence scores.
4. Apply the tuned per-class post-processing:

   | class | mask threshold | presence gate | min area |
   |---|---:|---:|---:|
   | `defect_a` | 0.20 | 0.00 | 60 px |
   | `defect_b` | 0.20 | 0.00 | 300 px |
   | `defect_c` | 0.30 | 0.00 | 150 px |
   | `defect_d` | 0.40 | 0.10 | 150 px |

   `mask = prob > thr`, kept only if `presence > gate` **and** `mask.sum() ≥ min_area`.
5. Show the overlay, the per-class presence score and area, the RLE table, and offer CSV / PNG downloads.

All of this is adjustable in the sidebar (model, TTA on/off, per-class threshold, gate, min area).

## 2. Results

| Model | Params | Tuned validation score (train-only fit) | Cross-fit |
|---|---:|---:|---:|
| Custom U-Net, random init | 7.8 M | 0.7262 | 0.7239 |
| ResNet-34 U-Net | 24.4 M | 0.7284 | 0.7264 |
| EfficientNet-B3 U-Net | 13.2 M | 0.7490 | 0.7464 |
| EfficientNet-B4 U-Net | 20.2 M | 0.7488 | 0.7465 |
| **SegFormer MiT-B3 U-Net** | 47.3 M | **0.7654** | **0.7629** |
| **B4 + MiT-B3 blend (deployed)** | 67.6 M | **0.7699** | **0.7666** |

* Official metric: `0.7 × foreground Dice + 0.2 × false-positive score + 0.1 × empty-prediction accuracy`.
* Validation scores above come from runs whose fit set excluded the 2,279 validation strips, so they are
  honest held-out numbers. The all-data refits used for the submission score 0.84–0.87 on that same reused
  subset and are *not* comparable.
* A 64-strip spot check of this repository's inference code reproduces the pipeline (score 0.89 on
  in-sample training strips, foreground Dice 0.85), which confirms the checkpoint → mask → metric path.

## 3. Repository layout

```
app.py                        Streamlit application (UI, exports)
surfaceguard/
  models.py                   ScratchUNet + smp.Unet factory (efficientnet-b4, mit_b3)
  inference.py                checkpoints, flip TTA, blend, post-processing, RLE, overlays
ckpt_final/                   trained weights, ~290 MB (fetched, see §4)
assets/samples/               bundled demo strips
scripts/download_weights.py   pulls the checkpoints from the Hugging Face Space
scripts/deploy_space.py       assembles + uploads the Space
scripts/make_demo_figure.py   regenerates docs/demo.png
Dockerfile                    Space image (CPU-only torch)
requirements.txt
HF_README.md                  Space card (front matter) used by the deploy script
docs/demo.png                 figure used in this README
reports/                      full project handoff document + Kaggle notebook
```

## 4. Run it

**Streamlit Community Cloud (the live app)** — this repo is deploy-ready, weights are fetched on
first run:

1. <https://share.streamlit.io/deploy?repository=23f3000174/surfaceguard-ai&branch=main&mainModule=app.py>
2. Sign in with GitHub, keep repo `23f3000174/surfaceguard-ai`, branch `main`, main file `app.py`.
3. **Deploy**. The first boot installs CPU torch (~2 min) and downloads the 290 MB of weights once.

**Docker** (works on any host, e.g. a Hugging Face *Docker* Space on a PRO plan)

```bash
docker build -t surfaceguard .
docker run -p 7860:7860 surfaceguard
# http://localhost:7860
# publishing:  export HF_TOKEN=hf_xxx && python scripts/deploy_space.py
```

**Local Python**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # CPU wheels via --extra-index-url
streamlit run app.py
# http://localhost:8501
```

Weights are ~290 MB and are **not** stored in this GitHub repository. The app downloads them on first
run; to pre-fetch them (no token needed, the repository is public):

```bash
python scripts/download_weights.py
```

The script needs `huggingface_hub` (`pip install huggingface_hub`), which is already pulled in by
`segmentation-models-pytorch`.

## 5. Training (summary)

* 11,393 labelled strips → **9,114 fit / 2,279 validation**, image-level stratified split on the ordered
  four-bit presence pattern (seed 42).
* Loss: `BCE(pos_weight=5) + 0.5·(1 − batch Dice) + 0.5·(1 − per-image Dice on positive pairs)
  + 0.5·BCE(presence)`.
* AdamW, weight decay 1e-4, batch 16, one warm-up epoch then cosine decay, gradient clipping 5.0, AMP,
  EMA, horizontal/vertical flips, reflected ±160 px shifts, contrast/brightness jitter, ±2° rotation,
  0.92–1.08 zoom, Gaussian noise, and 30 % extra draws of defect-bearing strips per epoch.
* Encoder LR 1e-4 (MiT-B3) / 3e-4 (B4), decoder 1e-3, 24 epochs on Modal GPUs; runs tracked in W&B.
* Thresholds, presence gates and minimum areas were tuned by a grid search on **out-of-fit** predictions
  (3,840 combinations), then the models were refit on all data.

## 6. Notes and limitations

* The four class names are dataset labels; their physical identities were not established.
* Small/thin defects (class A median area 472 px) can be lost to downsampling or the minimum-area filter.
* The deployed ensemble is CPU-only: ~0.7 s per strip on 8 threads, a few seconds on a Space's 2 vCPUs.
  MiT-B3-only (sidebar) is roughly 3× faster for a small accuracy drop.
* Predictions are a decision-support signal, not a certified inspection system.

## 7. Data, weights and citations

* Competition: <https://www.kaggle.com/competitions/industrial-surface-defect-detection>
* Weights are the project's own checkpoints (`ckpt_final/*.pt`), trained from scratch/ImageNet by the author.
* U-Net — Ronneberger et al., 2015 · EfficientNet — Tan & Le, 2019 · SegFormer — Xie et al., 2021 ·
  Segmentation Models PyTorch.

MIT licensed. Full project handoff: [`reports/SurfaceGuard_AI_Complete_Project_Handoff.md`](reports/SurfaceGuard_AI_Complete_Project_Handoff.md).

---
title: SurfaceGuard AI
emoji: 🔬
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Pixel-level defect segmentation for steel strips
---

# 🔬 SurfaceGuard AI

Pixel-level defect segmentation for industrial steel strips — four defect classes, a U-Net ensemble,
flip test-time augmentation and a few lines of per-class post-processing.

Pick one of the bundled strips (or upload your own) and the app returns the predicted mask of each defect
class, its presence score, the pixel area and the competition-format RLE strings as a CSV download.

![predictions](docs/demo.png)

**Model** — EfficientNet-B4 U-Net (weight 0.305) + SegFormer MiT-B3 U-Net (weight 0.695), 67.6 M parameters,
three-view flip TTA, per-class `threshold / gate / min_area` calibration.

**Score** — 0.73275 on the Kaggle `industrial-surface-defect-detection` leaderboard (83rd of 1,429 teams).

**Tips**

* The sidebar switches model (full ensemble / MiT-B3 only / B4 only / the custom scratch U-Net), turns TTA
  on or off and exposes the post-processing knobs.
* CPU inference: ~2 s per strip for the full ensemble; MiT-B3-only is about 3× faster.
* Strip 6 in the sample list is a clean strip — the interesting part there is that the model correctly
  predicts *nothing*.

Full code, training recipe and report: <https://github.com/23f3000174/surfaceguard-ai> ·
Mohammad Tayyab (23f3000174), IIT Madras BS in Data Science, Deep Learning & Generative AI project, Term 3 2026.

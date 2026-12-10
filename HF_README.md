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

Pixel-level defect segmentation for industrial steel strips — four defect classes, U-Net ensemble,
flip test-time augmentation and a handful of pixels of post-processing.

Upload a strip (or try a bundled sample) and the app returns the predicted mask of each defect class, the
presence score, the per-class pixel area and the competition-format RLE strings as a CSV download.

**Model** — EfficientNet-B4 U-Net (0.305) + SegFormer MiT-B3 U-Net (0.695), 67.6 M parameters,
three-view flip TTA, per-class `threshold / gate / min_area` calibration.
**Score** — 0.7328 on the Kaggle `industrial-surface-defect-detection` leaderboard (83rd of 1,429 teams).

Full write-up: see [README.md](https://github.com/23f3000174/surfaceguard-ai) · Author: Mohammad Tayyab (23f3000174),
IIT Madras BS in Data Science, Deep Learning & Generative AI project, Term 3 2026.

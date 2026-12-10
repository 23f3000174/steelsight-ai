---
license: mit
library_name: pytorch
tags:
  - image-segmentation
  - industrial
  - defect-detection
  - unet
  - efficientnet
  - segformer
datasets:
  - industrial-surface-defect-detection
metrics:
  - dice
---

# SteelSight AI — checkpoints

Trained weights for [SteelSight AI](https://github.com/23f3000174/steelsight-ai), a pixel-level
defect segmentation model for 128 × 800 industrial steel strips (classes `defect_a` … `defect_d`).

| file | architecture | params | role |
|---|---|---:|---|
| `ckpt_final/effb4.pt` | `smp.Unet` + EfficientNet-B4 encoder, 1-channel input, 4 mask classes + 4-class presence head | 20.2 M | ensemble member, weight 0.305 |
| `ckpt_final/mitb3.pt` | `smp.Unet` + SegFormer MiT-B3 encoder, same heads | 47.3 M | ensemble member, weight 0.695 |
| `ckpt_final/scratch.pt` | custom U-Net written from scratch | 7.8 M | baseline / demo option |

Every checkpoint is a dict with `model` (state dict), `epoch`, `name`, `ema`, `aug2`.

## Load

```python
import torch
from steelsight.models import build_model      # github.com/23f3000174/steelsight-ai
from huggingface_hub import hf_hub_download

path = hf_hub_download("tayyab995/steelsight-weights", "ckpt_final/mitb3.pt")
ck = torch.load(path, map_location="cpu", weights_only=True)
model = build_model("mitb3", pretrained=False)
model.load_state_dict(ck["model"])
model.eval()
```

Inference: normalise `(x/255 - 0.5)/0.5`, average the identity/horizontal-flip/vertical-flip
predictions, blend `0.305 × B4 + 0.695 × MiT-B3`, then per-class `threshold / gate / min_area`
filtering — see `steelsight/inference.py`.

## Results

Kaggle `industrial-surface-defect-detection`: **0.73275** (rank 83 / 1,429).
Tuned out-of-fit validation score of the train-only blend: **0.7699**.

## Live demo

<https://23f3000174-surfaceguard-ai-app-c15lwn.streamlit.app> · Code: <https://github.com/23f3000174/steelsight-ai>

MIT license. Author: Mohammad Tayyab (23f3000174), IIT Madras BS in Data Science.

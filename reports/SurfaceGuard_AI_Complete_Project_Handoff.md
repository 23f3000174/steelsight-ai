# SurfaceGuard AI — Complete project handoff for another AI

**Project:** Industrial Surface Anomaly Segmentation  
**Author:** Mohammad Tayyab, roll number `23f3000174`  
**Course:** IIT Madras BS in Data Science, Deep Learning and Generative AI Project, Term 3, 2026  
**Evidence snapshot:** 10 December 2026  
**Purpose:** Give another AI enough context to explain, review, document or extend this project when it receives this Markdown file alone.

## 1. Read this first

SurfaceGuard predicts pixel masks for four kinds of industrial surface defects in long, narrow images. It is a supervised, multilabel semantic segmentation project. The final Kaggle submission uses two U-Nets, one with an EfficientNet-B4 encoder and one with a SegFormer MiT-B3 encoder, blended after three-view test-time augmentation and followed by class-specific filtering. The selected **Kaggle Version 7 scored 0.73275 and ranked 83rd of 1,429 teams** in the leaderboard snapshot inspected during report preparation. The executed local notebook records **0.73288** for a closely related local submission. Keep those two results attached to their respective artifacts.

The strongest single model in the completed train-only experiments was **MiT-B3 U-Net**, with **0.751286** before post-processing tuning, **0.765421** after tuning and **0.762880** in the logged cross-fit calibration estimate. Its best checkpoint was **epoch 11 of 24**. The train-only **B4 + MiT-B3** blend is recorded in the local notebook at about **0.7699 tuned / 0.7666 cross-fit**. These internal measures have different roles from the external Kaggle result. The all-data MiT-B3 run's **0.866081 tuned score** uses images that were also in training. The final all-data ensemble's **0.8595** notebook score also uses the reused subset.

**No checkpoint binaries accompany this handoff.** The file includes model architecture, training settings, checkpoint provenance where known, inference and calibration logic, an audit of all 21 W&B records and their epoch histories. This supports documentation and reasoning. Running the trained system requires the corresponding `.pt` files or new training, plus appropriate data and code. The names of artifacts below are historical provenance and do not imply that the receiving AI has access to them. Credentials are omitted.

The [competition](https://www.kaggle.com/competitions/industrial-surface-defect-detection), [Kaggle Version 7 notebook](https://www.kaggle.com/code/mohammadtayyabbhatti/dl-23f3000174-notebook-t32026?scriptVersionId=376239128), [course repository](https://github.com/23f3000174/DL-23f3000174-2026t3), and [W&B project on Forge](https://forge.coreweave.com/wandb/23f3000174-DL/23f3000174-t32026) Token to access: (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) 

### How to interpret the evidence

| Evidence | Use |
|---|---|
| Kaggle leaderboard and selected notebook version inspected for the report | External score and version-specific rank snapshot |
| Executed Kaggle notebook and executed final local notebook | Model construction, exact final recipes, observed outputs, evaluation and submission flow |
| W&B API export of run summaries, configs and epoch histories | Run state, experiment split, architecture, best and final metrics, repeated histories and durations |
| Earlier local notebook copy and separately supplied ensemble JSON / CSV | Intermediate ensemble history and configuration |
| Earlier project notes and milestone history | Development narrative, baseline scores and hardware problems. Some details have less complete provenance than the final runs |
| Small held-out diagnostic conducted for the report | Concrete failure examples. The sample is intentionally class balanced |

## 2. Problem and dataset

The competition presents industrial strip images and asks for locations of defects. A class label alone says which defect might exist somewhere in an image, but a submission needs its exact binary pixel mask. Each strip can have no defect, one defect type, or multiple types. Different masks can overlap. The names `defect_a`, `defect_b`, `defect_c`, `defect_d` are the dataset labels. Their physical identities were not established for the project.

| Item | Value |
|---|---|
| Labelled images | 11,393 |
| Labelled image–class rows | 45,572 |
| Test images / submission rows | 3,000 / 12,000 |
| Image size | 128 high × 800 wide, 102,400 pixels |
| Dataset images | JPEG, loaded in grayscale for the final pipeline |
| Clean and defective training images | 5,516 clean, 5,877 with at least one positive class |
| Label representation | One row per `image_id` and `defect_type`, RLE stored in `mask_rle` |
| Extra training columns shown in notebook | `width`, `height` |
| Training split | 9,114 fit and 2,279 validation, seed 42, stratified by ordered four-bit presence pattern |

| Class | Labelled positives | Prevalence per image | Median positive mask area |
|---|---:|---:|---:|
| A | 1,081 | 9.49% | 472 px |
| B | 313 | 2.75% | 620 px |
| C | 4,100 | 35.99% | 2,313 px |
| D | 1,707 | 14.98% | 5,143 px |

Class counts can overlap. Class B has roughly 13 times fewer examples than C, while A has the smallest median positive mask. This creates both an image-level rare-class problem and a pixel-level foreground sparsity problem. An all-background predictor can achieve high pixel accuracy while missing every defect. A small predicted false positive can cost little under area-based scoring while still losing the empty prediction credit.

EDA covered clean vs defective counts, class counts, number of labels per image, co-occurrence, overlap inspection, area distributions and RLE overlays. The final notebook forms its co-occurrence matrix with `present.astype(int).T @ present.astype(int)`. It sums the run lengths to obtain each mask area and plots area on a log scale. The earlier project also explored how naive Dice summaries can overreward empty predictions.

### Input, mask and split conventions

- The Kaggle data root used in Version 7 is `/kaggle/input/competitions/industrial-surface-defect-detection/public`. Expected files are `train.csv`, `sample_submission.csv`, `train/<image_id>.jpg` and `test/<image_id>.jpg`.
- Pivot training annotations on image ID with columns in fixed A/B/C/D order. In the supplied annotation table the notebook uses non-nullness to detect class presence. Robust ingestion of a modified table should also treat whitespace-only strings as empty.
- Define a string such as `1010` from the ordered four presence flags. Use this image-level pattern for stratification. Splitting rows instead of images would leak images across sets.
- Store raw images as `uint8` when practical. Load grayscale with OpenCV, add one channel, convert to float, divide by 255 and transform with `(x - 0.5) / 0.5`. At inference the model input is `(N, 1, 128, 800)`.
- Decoded mask arrays are `(N, 4, 128, 800)`, with values 0 or 1. Cast to float for the loss and to bool or an appropriate sum dtype for evaluation. A presence target is true whenever its decoded class mask has positive area.
- RLE uses **1-based starts** and **column-major order**. For a pair `start length`, write ones into `flat[start - 1 : start - 1 + length]`, then reshape to `(128, 800)` with `order="F"`. A missing or blank training RLE becomes an all-zero mask. Encoding uses the same order with zero sentinels and transitions.
- The split was reused for monitoring all-data refits so the monitoring set stays comparable in composition. It is an independent holdout only for runs fit on the 9,114 training images. The training protocol used seed 42, but that does not establish exact determinism across different devices or dependency builds.

## 3. How the project evolved

### Phase A — Early experiments and the shift to segmentation

The early warm-up explored image-level or texture-based predictions and encoders including ResNet, ConvNeXt and DenseNet. Historical notes record a progression around **0.35285 → 0.44586 → 0.47484** (log pooling) **→ 0.477**. These are early submission numbers with incomplete per-run provenance. Keep them as development history. A classification probability may identify a defect but cannot supply the contour that drives foreground Dice. The project therefore moved to direct pixel segmentation with a U-Net-style encoder and decoder.

An early scratch segmentation submission scored **0.55507**. A stronger scratch baseline reached **0.68387**, associated with Kaggle Version 4 in the historical review. Other intermediate notes record **0.69993** and **0.6807** (short labels `ae616` and `facf` in project notes). A separate earlier Modal experiment was reported around **0.67357**. These historical values are submission snapshots, not results of a single controlled sweep. The working target was **0.73+**, with 0.75 a stretch goal.

### Phase B — Course milestones

| Milestone | Work completed | Why it mattered |
|---|---|---|
| 1 — EDA, RLE and baseline | Inspected class prevalence, co-occurrence, overlaps and mask shapes. Implemented RLE decode/encode and a first baseline. Compared naive Dice with the official metric and created the stratified split | Established the data contract and prevented misleading performance from empty masks |
| 2 — Dataset, loader and baseline U-Net | Built the image/mask pipeline and trained an early ResNet-34 U-Net with BCEWithLogitsLoss. Baseline notebook examples used batch tensors `(4,3,128,800)` and `(4,4,128,800)` | Verified alignment and the ability to train end to end. The early 3-channel baseline is distinct from the final grayscale path |
| 3 — Transfer learning and comparisons | Compared pretrained segmentation backbones and U-Net variants, with theory and model-comparison work | Established the scratch vs pretrained comparison and explored ways to improve localization |
| 4 — Imbalance and training optimization | Explored bounded square-root sampling, warm-up/cosine scheduling, early stopping and rollback, AMP, gradient accumulation, one-factor-at-a-time tests, a 1,200-image working subset and area filtering | Helped debug minority defects and stable training. The final recipe uses class-positive extra draws, so it should not be described as identical to the milestone sampler |
| 5 — Inference and calibration | Swept thresholds, presence gates and areas, tested flip TTA and ensembling, and explored connected components | Identified a better score/false-positive trade-off. The final implemented area rule uses total class-mask area |

Early five-epoch baseline notes give training loss approximately **0.7718 → 0.4254** and validation loss **0.8691 → 0.5383**, best at epoch 5. This precedes the later W&B ResNet runs. The course repo was used for milestone branches and the main branch had milestones 1–5 by late November according to the project notes. The user later asked to skip any new commit work and focus on the report. Do not infer a new commit or deployment from the report work.

### Phase C — Modal training, experiments and local inference

Training and experiment tracking moved to Modal GPUs for the stronger runs. Published project evidence includes the original train-only 30-epoch scratch/R34/B3/B4 configuration and the later MiT-B3 run. The stronger v2 recipe added EMA and stronger geometry/noise and produced four completed all-data refits. The fifth architecture, ResNet-34, was used in completed train-only experiments and early baselines, and was excluded from the final inference blend.

An earlier H100 experiment was organized under Modal volume `industrial-defect-project`, with `/outputs/surface73`, a roughly 2 GB cache under `/tmp/surface73_cache`, names such as `b3_best.pt`, `b3_latest.pt`, and `b3_history.csv`. Earlier notes record a B3 validation metric near 0.7119 at epoch 17 in that run. The final W&B comparison uses the exact audited `val_score`, tuned score and calibration estimate. Do not substitute the older log metric for those values.

The local RTX 5060 Laptop GPU had about 8 GB VRAM and the host about 16 GB RAM. Earlier experiments also used Q RTX 8000 cloud resources and considered Kaggle T4. Dense image–class probability maps are expensive to retain. One float32 full-validation tensor for 2,279 × 4 × 128 × 800 pixels alone is about 3.48 GiB. Multiple models, masks and intermediate buffers increase this quickly. Historical notes mention swap use and notebook restarts. The final local inference loop keeps probabilities in batches, post-processes them promptly and stores RLE strings in a dictionary. This does not require all models' dense predictions for every image in memory at once.

### Phase D — Ensembles, selection and report

| Step | Active model(s) | Recorded score | Evidence |
|---|---|---:|---|
| First strong blend | Scratch + EfficientNet-B3 + EfficientNet-B4 | 0.71188 | Local notebook narrative, train-only blend |
| Intermediate refit blend | EfficientNet-B3 + EfficientNet-B4 | 0.71678 | Final local notebook's score progression, EMA/stronger aug and all-data weights |
| Final local iteration | EfficientNet-B4 + MiT-B3 | 0.73288 | Executed local notebook's narrative for Kaggle score |
| Selected Kaggle Version 7 | EfficientNet-B4 + MiT-B3 | **0.73275** | Verified leaderboard and selected submission during report preparation, rank **83/1,429** |

The six-page report was delivered in PDF and DOCX and then updated with a W&B API audit. It covers the problem, preprocessing, all five architectures, training, evaluation, error analysis and lessons. The supplied academic template uses NLP examples and asks for a transformer, custom model, tokenization and an RNN-based model. For this vision project the report explains grayscale tensors and MiT overlapping patch embeddings, and describes the real custom U-Net, pretrained CNNs and fine-tuned MiT-B3. There was no documented RNN run. A separate deployment was discussed for bonus marks. The recorded outcome here is the finished report and run audit, with no verified live deployment URL.

## 4. Metric, thresholds and why they matter

For one image–class pair let `T` be the true mask area, `P` the predicted area and `I` the intersection area. `T > 0` defines a positive pair.

```text
Dice for a positive pair = 2 * I / (T + P)
ForegroundDice = mean(Dice over all positive image–class pairs)
FPScore = 1 - mean(P / (128 * 800) over negative image–class pairs)
EmptyAcc = mean(P == 0 over negative image–class pairs)
Score = 0.70 * ForegroundDice + 0.20 * FPScore + 0.10 * EmptyAcc
```

The official foreground term pools positive pairs. A macro average of the four class-specific Dice means weights the rare classes equally and answers a different question. Earlier analysis also reported `score_macro`, `score_mix`, pixel F1/accuracy and presence macro-F1. The intermediate recipe artifact explicitly stores pooled, macro and mixed variants. Preserve field names whenever quoting a value. The official weighted score of an all-empty predictor is **0.30** as long as the evaluation has positives and negatives.

The monitor score during training uses threshold **0.5**, presence gate **0.3**, minimum area **60 px** for every class and no TTA, per the local notebook. The tuned score uses a post-processing calibration pass. The cross-fit score is a logged calibration estimate computed with separate fit/evaluation portions of validation predictions. The available records do not prove separately retrained model folds. In all-data runs, the original model has already seen the evaluation images even if the logged field is called `crossfit_val_score`. A value from an early training epoch can also be higher than the run's last epoch, which is common for the held-out runs.

The Kaggle notebook illustrates calibration on the separately loaded `mitb3_trainonly.pt` with three-view TTA. It searches these grids:

- Mask thresholds `[0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]`.
- Presence gates `[0, 0.10, 0.20, 0.30, 0.40]`.
- Minimum areas `[0, 30, 60, 100, 150, 300]` pixels.

There are 240 combinations per class and 960 class-combination evaluations. At a given threshold it caches per-pair areas and intersections, then zeroes statistics for pairs removed by the gate or area cutoff. It maximizes the weighted contribution of each class using total positive and negative counts across all classes as denominators, matching the pooled metric. The network is unchanged by this calibration.

| Class | Train-only MiT-B3 diagnostic recipe (threshold, gate, min area) | Final B4/MiT-B3 blend recipe (threshold, gate, min area) |
|---|---|---|
| A | 0.20, 0.10, 0 | 0.20, 0.00, 60 |
| B | 0.30, 0.00, 300 | 0.20, 0.00, 300 |
| C | 0.30, 0.00, 150 | 0.30, 0.00, 150 |
| D | 0.60, 0.20, 0 | 0.40, 0.10, 150 |

The final notebook says the submission parameters were picked with the same type of search on train-only blend predictions and then applied to the all-data refits. The full calibration predictions and fold assignments are not included here. Treat the demonstrative MiT-only sweep and the final constants as distinct evidence. Area filtering checks the **whole mask per class per image**. It keeps every pixel in the thresholded mask if the pair qualifies. It does not remove each small connected component independently.

## 5. Model architecture and training interface

All five models produce two tensors for every batch:

- Full-resolution mask logits `(N, 4, 128, 800)`.
- Presence logits `(N, 4)`.

Each class receives an independent sigmoid at inference. Softmax would impose competition among class channels and would change the representation of overlap and background. The presence head learns a coarser question from the deepest features. It can veto an otherwise plausible mask during post-processing.

| Key | Architecture | Initialization | Parameters | Role |
|---|---|---|---:|---|
| `scratch` | Custom U-Net written in PyTorch | Random | 7,766,664 | Small baseline, included in first blend; completed train-only and final all-data runs |
| `r34` | U-Net, ResNet-34 encoder | ImageNet encoder | 24,432,584 | Early baseline and later transfer-learning comparison |
| `effb3` | U-Net, EfficientNet-B3 encoder | ImageNet encoder | 13,160,288 | Efficient CNN alternative, used in earlier blends |
| `effb4` | U-Net, EfficientNet-B4 encoder | ImageNet encoder | 20,227,056 | One of the two final submission models |
| `mitb3` / `mitb3_v2` | U-Net decoder with hierarchical Mix Transformer B3 encoder | ImageNet encoder | 47,349,064 | Best completed single model and main member of final blend |

### Custom U-Net

The entry block takes one channel into 32 channels. The next four blocks follow max pools by 2, with channels 64, 128, 256 and 512. Their spatial sizes are 128×800, 64×400, 32×200, 16×100 and 8×50. Each block has two 3×3, padding-1 bias-free convolutions, each followed by BatchNorm and ReLU. The reverse path applies stride-2 transposed convolutions, concatenates the corresponding skip tensor, and runs another double convolution block. The final 1×1 convolution maps the 32-channel output to four mask logits. The auxiliary path concatenates global mean and max summaries of the 512-channel bottleneck, then applies dropout 0.2 and a linear layer from 1,024 to 4.

### ResNet-34 encoder

ResNet-34 uses a residual stem and basic-block stage depths `[3, 4, 6, 3]`. Residual connections support gradient flow in a deeper CNN. The U-Net decoder upsamples and combines multiscale encoder features to recover spatial detail. The W&B completed run selected epoch 29. An uploaded file of the same model family contains epoch 8. This distinction matters when deciding whether the completed-run numbers could be regenerated from that particular file.

### EfficientNet encoders

EfficientNet combines mobile inverted bottleneck-style feature blocks and compound scaling. B3 is smaller than B4 in the implemented U-Nets. In the audited train-only experiments they were closely matched: B3 wins by about 0.00024 tuned score, while B4 leads by about 0.00007 in cross-fit. Such tiny differences on one split do not establish a universal ordering. Both were tried in the intermediate blend, and the final model pair retains B4.

### Mix Transformer B3 encoder

The MiT encoder from SegFormer builds a hierarchy of spatial feature resolutions with learned overlapping patch embeddings. Its spatially reduced attention gives the model context across the long strip. Overlap and the hierarchy retain spatial continuity and multiscale structure. The actual model uses a **U-Net decoder and an auxiliary presence head**, so “SegFormer” in file names or notes refers to the MiT-B3 backbone. The original SegFormer MLP decoder is not the decoder in this project. The report's discussion of “tokenization” refers to image patch embeddings, with no BPE or text vocabulary. The encoder is fine-tuned with a lower LR than the decoder and heads. Parameter groups in the training function update all layers.

In the Kaggle notebook, the pretrained implementations use `segmentation_models_pytorch.Unet` with `in_channels=1`, `classes=4` and `aux_params=dict(classes=4, dropout=0.2)`. The final notebook's encoder map is `effb4 → efficientnet-b4` and `mitb3 → mit_b3`. The local helper exposes R34 and B3 as well. Re-create the architecture with `encoder_weights=None` when loading a full trained state dict. Choose the ImageNet weights for a fresh transfer-learning run where allowed. Inference `encoder_weights=None` is a constructor choice and does not undo the pretrained training history of the state dict.

## 6. Training recipe

### Batches, optimizer and augmentations

1. Cache image and mask arrays as appropriate and use fit IDs only for a train-only run. The all-data refits take all 11,393 labelled examples.
2. For each epoch start with one index per training image. Add `int(0.3 * n)` extra draws, choosing a nonempty positive-class pool and then one image from that pool. Shuffle. This rebalances training exposure without deleting clean images. A multilabel positive can be in multiple pools.
3. Apply matched image/mask horizontal and vertical flips (each probability 0.5). The notebook adds reflected horizontal shifts with probability 0.4, by padding 160 px on each side and cropping a width-800 window from a random offset 0–320.
4. Apply intensity contrast around the image mean with factor 0.8–1.2 and brightness offset −0.1 to +0.1. Aug2 adds random rotation within ±2°, zoom 0.92–1.08 with probability 0.5 and Gaussian noise with an amplitude in 0–0.02 as shown in the notebook. For affine warps use bilinear interpolation for the image and nearest neighbor for masks, with reflection padding. Clamp intensities to [0,1] before normalization. Photometric changes only touch the image.
5. Use AdamW with weight decay `1e-4`, batch size 16, one warm-up epoch, cosine decay toward 1% of base learning rate, and gradient norm clipping at 5.0. The exhibited training function computes loss in float32 and uses CUDA autocast and gradient scaling, with unscale before clipping.
6. For v2, update EMA with `min(0.999, (2 + step) / (11 + step))`. The notebook's implementation takes a copy in eval mode and updates floating-point state values. Use the checkpoint's stored selected/EMA model for its intended inference configuration.
7. Track per-epoch losses, mask and presence metrics, official score, elapsed time, and final calibration summaries. Select the best checkpoint by the experiment's monitor convention, keeping track of which epoch and split produced it.

### BCE, Dice and presence loss

Let `seg` be mask logits, `cls` presence logits, `y` binary masks, `p = sigmoid(seg)` and `has = (sum(y, spatial_dims) > 0)`.

```text
L = BCEWithLogits(seg, y, pos_weight=5)
    + 0.5 * (1 - mean(batch Dice over classes))
    + 0.5 * (1 - mean(image-class Dice among positive pairs))
    + 0.5 * BCEWithLogits(cls, has)
```

Batch Dice aggregates over batch and spatial axes per class. Image Dice aggregates over the spatial axes for each pair. Both use smoothing +1 in numerator and denominator in the notebook. When a batch has no positives, the image Dice term is a zero-valued tensor with a valid gradient path. BCE keeps useful supervision for negatives. The batch term encourages larger overlap while the per-image positive term gives smaller objects a contribution. Presence BCE trains independent labels without thresholding the model's logits in the training loss.

### Configured epochs and learning rates

| Run family | Models | Epochs configured | Encoder LR | Decoder/head LR |
|---|---|---:|---|---|
| Main train-only CNN comparison | Scratch | 30 | — | `2e-3` for all parameters |
| Main train-only CNN comparison | R34, B3, B4 | 30 | `3e-4` | `1e-3` |
| MiT-B3 train-only v2 | MiT-B3 | 24 | `1e-4` | `1e-3` |
| All-data v2 refits | Scratch | 30 | — | `2e-3` |
| All-data v2 refits | B3 and B4 | 24 | `3e-4` | `1e-3` |
| All-data v2 refit | MiT-B3 | 24 | `1e-4` | `1e-3` |

The generic `pretrained=true` and encoder/decoder config fields logged for scratch should not be interpreted as scratch actually using an ImageNet encoder. Its implemented model begins with random initialization and a single optimizer group. Where the older configs lack `ema`, `aug2` or `all_data`, the downstream audit distinguishes those records from the explicit v2 config. The epoch histories show training and validation/monitor behavior. Interrupted states establish whether the run finished, but they do not identify the cause of a crash.

The Kaggle notebook's small training demonstration runs *one epoch* on 500 images and evaluates 200 validation images. Its saved loss is **1.8732**, and its demo score is **0.3221**. The notebook demonstrates the training function and loads full trained weights for the final prediction. Do not compare the demo score to a full trained model as though the training budget were the same.

## 7. Model results and run selection

### Comparable results from train-only training

Below are completed runs whose fit sets excluded the validation images. “Best raw” is the maximum logged `val_score` across epochs. “Last raw” is from the last epoch and can be lower. Post-processing summaries use the selected checkpoint.

| Model | Selected W&B ID | Logged epochs | Selected epoch | Best raw | Last raw | Tuned | Cross-fit |
|---|---|---:|---:|---:|---:|---:|---:|
| Scratch | `jc3du16u` | 30 | 30 | 0.700219 | 0.700219 | 0.726203 | 0.723924 |
| ResNet-34 | `u25u0lo9` | 30 | 29 | 0.704795 | 0.704589 | 0.728382 | 0.726416 |
| EfficientNet-B3 | `1t627wsw` | 30 | 17 | 0.725160 | 0.717892 | 0.749013 | 0.746445 |
| EfficientNet-B4 | `gf2x3x61` | 30 | 26 | 0.725132 | 0.724333 | 0.748776 | 0.746515 |
| MiT-B3 v2 | `wt48rq8d` | 24 | 11 | **0.751286** | 0.741006 | **0.765421** | **0.762880** |
| Scratch + B3 + B4 | Earlier local notebook summary | — | — | — | — | 0.7594 | 0.7575 |
| B4 + MiT-B3 | Final local notebook summary | — | — | — | — | **0.7699** | **0.7666** |

MiT-B3 leads the completed single models on all three comparison metrics. Its tuned advantage over scratch is about 0.03922 points. The final blend's cross-fit estimate is about 0.00372 above the best single model. These comparisons combine changes in the encoder and training recipe, notably the v2 MiT training setup, so they do not isolate a pure causal architecture effect. At inference, the final pair totals about 67.58 million parameters and runs six model/view combinations per input. In resource-constrained settings the strongest single model or a smaller CNN could be considered if weights and benchmarking resources become available.

### All-data refits

These models fit 11,393 labels. Metrics shown here use the same 2,279 images as monitoring targets. The originals of those images were already included in training.

| Run | ID | Epoch | Raw score | Tuned score | Logged cross-fit field | Final train loss | Final monitor loss | Summed epoch minutes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch | `mbqng2kh` | 30 | 0.758170 | 0.771752 | 0.769124 | 0.517147 | 0.427297 | 17.52 |
| B3 v2all | `97gwoeh8` | 24 | 0.828054 | 0.834330 | 0.832657 | 0.333584 | 0.272043 | 26.95 |
| B4 v2all | `6baai1af` | 24 | 0.838074 | 0.843449 | 0.842386 | 0.305009 | 0.250949 | 35.06 |
| MiT-B3 v2all | `cga9r8ex` | 24 | 0.860831 | 0.866081 | 0.864466 | 0.245278 | 0.207886 | 46.10 |

### Interrupted attempts and duplicate logs

W&B returned **21 records**: 11 finished, 9 crashed and 1 killed. Among the finished records, seven trained on the 9,114-image fit set and four trained on all data. Two pairs of finished train-only runs have identical epoch-level loss and score sequences. Keep both original IDs for provenance and count one representative per pair when comparing architectures. Scratch `jc3du16u` equals `w77ozucc` in those metrics, and R34 `u25u0lo9` equals `z6wuo369`. Logged wall times can differ within a matching pair.

| Interrupted ID | Model | State | Epoch rows | Best raw score in partial history |
|---|---|---|---:|---:|
| `rfnfbxwa` | B4 | Killed | 3 | 0.670462 at 2 |
| `jbsu0ge5` | R34 | Crashed | 8 | 0.664749 at 8 |
| `37kitbkw` | B3 | Crashed | 4 | 0.681140 at 4 |
| `51pjci56` | Scratch | Crashed | 7 | 0.606738 at 7 |
| `ryyv5aua` | B4 | Crashed | 0 | — |
| `myv0np60` | B3 | Crashed | 0 | — |
| `chyp4g1j` | R34 | Crashed | 3 | 0.600963 at 2 |
| `mxvw7fjp` | Scratch | Crashed | 3 | 0.535732 at 2 |
| `hrew2xjy` | B4 | Crashed | 12 | 0.710687 at 11 |
| `f481be7f` | B3 | Crashed | 20 | 0.725160 at 17 |

The 20-epoch interrupted B3 record reaches the same maximum observed in the completed B3 record. That coincidence does not provide an independently completed experiment or a tuned summary. A zero-history record means no epoch metrics were retrieved. Hardware and memory challenges occurred in the broader project, but there is no verified failure attribution for each W&B ID.

## 8. Inference and the three ensemble recipes

### Final B4 + MiT-B3 inference

1. Load the compatible architecture and full trained checkpoint for each member. The Kaggle notebook instantiates the architecture, loads `ck["model"]`, moves to device and calls eval. It loads scratch and a train-only MiT checkpoint for evaluation/demonstrations, as well as the two final test predictors.
2. Normalize inputs in class order A/B/C/D. For each model evaluate the original image, horizontal flip (width axis), and vertical flip (height axis). Convert logits to float probabilities with sigmoid. Reverse the corresponding flip on the mask probability field before averaging. Presence scores are scalars per pair, so average them without a spatial operation.
3. Round each model's averaged mask probabilities and presence probabilities to increments of 1/255 to match calibration. This is **prediction rounding**, separate from the choice of mixed precision and separate from quantizing a model's weights.
4. Blend probabilities before thresholding. Kaggle uses **0.305 × B4 + 0.695 × MiT-B3**. The final local fallback recipe records **0.30516491334067225 × B4 + 0.6948350866593277 × MiT-B3**. An `ensemble_report.json` in the active local checkpoint directory can override the fallback. The saved executed notebook prints the final two-model recipe. The separately uploaded earlier B3/B4 JSON is different.
5. For each image and class, `mask = seg_prob > threshold`. Keep it if `presence_prob > gate` and `mask.sum() >= min_area`. Otherwise set that full class mask to zero. Use the final settings in section 4.
6. Encode each mask and join it to the existing Kaggle sample rows by `(image_id, defect_type)`. Do not change the sample's order, identifiers or defect names.

```text
for batch in image_batches:
    blended_seg, blended_pres = 0, 0
    for model, weight in [(B4, 0.305), (MiT_B3, 0.695)]:
        probs = []
        for transform in [identity, horizontal_flip, vertical_flip]:
            seg_logits, presence_logits = model(transform(batch))
            probs.append((undo_transform(sigmoid(seg_logits)),
                          sigmoid(presence_logits)))
        seg, pres = round_to_255_steps(mean_over_views(probs))
        blended_seg += weight * seg
        blended_pres += weight * pres
    for class_index in [A, B, C, D]:
        candidate = blended_seg[:, class_index] > threshold[class_index]
        keep = (blended_pres[:, class_index] > gate[class_index]) &
               (area(candidate) >= min_area[class_index])
        mask = candidate & keep_broadcast_to_spatial_dimensions
        encode_each_mask_and_record_by_image_and_class(mask)
```

The local executed notebook used CUDA with a logged NVIDIA GeForce RTX 5060 Laptop GPU and PyTorch `2.13.0+cu130`. It uses BF16 autocast for CUDA compute capability at least 8 and FP16 for older supported CUDA devices. Kaggle uses FP16 autocast in the notebook and stores cached segment predictions as CPU float16 after rounding. The local path streams the probabilities within each batch and uses the full-precision blend weights in its fallback. Threshold sensitivity makes exact numerical behavior relevant. The records do not isolate which individual change accounts for the **0.00013** difference between the two Kaggle score values.

### Earlier scratch + B3 + B4 recipe

The earlier notebook copy's built-in fallback for the **0.71188** stage records:

| Member | Weight |
|---|---:|
| Scratch | 0.24563879317454615 |
| EfficientNet-B3 | 0.3637283519765802 |
| EfficientNet-B4 | 0.3906328548488737 |

| Class | Threshold | Gate | Min area |
|---|---:|---:|---:|
| A | 0.20 | 0.00 | 60 |
| B | 0.20 | 0.10 | 30 |
| C | 0.30 | 0.00 | 100 |
| D | 0.30 | 0.10 | 60 |

The earlier notebook narrative documents train-only blend tuned/cross-fit values 0.7594/0.7575. The attached earlier notebook copy has unexecuted cells and an `ALL_DATA=True` code flag. Use the narrative as historical provenance and use actual checkpoint metadata and executed output when determining which weights were evaluated in a run.

### Intermediate B3 + B4 all-data substitution recipe

A separately supplied `ensemble_report.json` selects B3/B4 with weights **0.4881254069447515 / 0.5118745930552484**. The selected candidate has mixed **0.733465**, pooled **0.756135**, macro **0.710795**, pooled foreground Dice **0.659064** and empty accuracy **0.948925** before the later threshold variants documented in the JSON. It records `test_replace` mapping `effb3 → effb3_v2all` and `effb4 → effb4_v2all`.

| Output key in JSON | Alpha | A (threshold, gate, area) | B | C | D | Tuned score logged in JSON |
|---|---:|---|---|---|---|---:|
| `submission.csv` | 0.5 | 0.15, 0, 100 | 0.15, 0, 100 | 0.30, 0, 150 | 0.30, 0.10, 0 | 0.7579 |
| `submission_pooled.csv` | 1.0 | 0.25, 0, 60 | 0.15, 0.10, 100 | 0.30, 0, 150 | 0.30, 0.10, 0 | 0.7581 |
| `submission_macro.csv` | 0.0 | 0.15, 0, 100 | 0.15, 0, 0 | 0.30, 0, 200 | 0.30, 0.10, 0 | 0.7578 |

The JSON's tuned entries are marked `in_sample` with respect to calibration. This wording alone does not establish the fit membership of every model that supplied the original validation predictions. The JSON names explicit refit replacements for test. The separately supplied `sub_v2all.csv` has 3,000 unique IDs, 12,000 rows and nonempty predictions for A/B/C/D of **631 / 201 / 1,520 / 1,012**. The corresponding approximate rates match the JSON's primary test variant at three-decimal precision. The final local B4/MiT-B3 notebook prints different rates of **0.160 / 0.053 / 0.458 / 0.307**. Do not use `sub_v2all.csv` or the intermediate JSON as the final B4/MiT-B3 recipe or manifest.

## 9. Submission generation and practical checks

The Kaggle submission path is `/kaggle/working/submission.csv`. The final local filename printed is `outputs/submission_local.csv`, with a loop time of **89 seconds** once the test images were loaded. Local reused-validation evaluation took about **35 seconds** for the single models and **69 seconds** for the blend in the saved run. These timings describe those executions and can vary widely with device, batch size and caching.

Submission columns are exactly `ID,image_id,defect_type,mask_rle`, with 12,000 rows and 3,000 unique image IDs. Write one row per expected pair. Treat an empty prediction as **one literal space** (`" "`) because a blank field may be parsed as null. Preserve sample order and IDs by starting with a copy of the sample sheet and assigning only the mask column. The final local notebook reads back with `keep_default_na=False, dtype=str`, checks exact columns and length, checks all non-mask columns match the sample and verifies no mask field is the empty string. Earlier submission work fixed the null-mask issue.

Compact reference implementations of the notebook format:

```python
import numpy as np

H, W = 128, 800
CLASSES = ("defect_a", "defect_b", "defect_c", "defect_d")

def decode_rle(value):
    flat = np.zeros(H * W, dtype=np.uint8)
    if isinstance(value, str) and value.strip():
        indices = [int(token) for token in value.split()]
        for start, length in zip(indices[0::2], indices[1::2]):
            flat[start - 1 : start - 1 + length] = 1
    return flat.reshape((H, W), order="F")

def encode_rle(mask):
    flat = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    padded = np.concatenate(([0], flat, [0]))
    edges = np.flatnonzero(padded[1:] != padded[:-1]) + 1
    if not edges.size:
        return " "
    edges[1::2] -= edges[::2]
    return " ".join(map(str, edges))
```

These routines assume valid competition RLE and a binary input image of the correct size. For validation of data supplied by a user, check even token count, bounds, positive lengths and dimensions. For a quick round-trip geometry check, a single active pixel at zero-based row 2 and column 3 is encoded as `387 1` because the flat index is `3 * 128 + 2`, then add one. An all-one image encodes to `1 102400`.

## 10. Results, error analysis and interpretation

### Final Kaggle notebook on the reused validation subset

The notebook applied the final recipe to each model and the blend after TTA. All rows in this table are in-sample for the checkpoints that produced them.

| Model | Score | Fg. Dice | FP score | Empty accuracy | A Dice | B Dice | C Dice | D Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 0.7683 | 0.6805 | 0.9991 | 0.9216 | 0.5356 | 0.6373 | 0.6764 | 0.7898 |
| B4 | 0.8371 | 0.7689 | 0.9999 | 0.9885 | 0.6361 | 0.6928 | 0.7728 | 0.8575 |
| MiT-B3 | 0.8610 | 0.8023 | 1.0000 | 0.9937 | 0.6683 | 0.7214 | 0.8115 | 0.8797 |
| B4 + MiT-B3 | 0.8595 | 0.8001 | 1.0000 | 0.9943 | 0.6693 | 0.7290 | 0.8075 | 0.8778 |

The blend does not have the highest score on this particular reused subset. It improves A and B Dice and empty accuracy slightly over MiT-B3 on that table, while C and D are lower. The aggregate fit score falls slightly. The rationale for the final blend comes from the documented train-only calibration comparison and the submitted Kaggle results. A separate public test score for MiT-B3 alone with otherwise identical settings is not established here. The displayed FP score of 1.0000 is rounded.

The final local notebook also prints an ensemble score **0.8595** on the reused subset, macro-score **0.8390**, foreground Dice **0.8001**, FP score **1.0000** rounded, empty accuracy **0.9940**, pixel accuracy **0.9980**, pixel F1 **0.8787**, and presence macro-F1 **0.9578**. Its fixed-parameter single-model scores are **0.8381** (B4) and **0.8608** (MiT-B3). Compare these with the correct metric definition and evaluation recipe, as these are separate figures from the tuned table above.

### Held-out diagnostic added during report preparation

The epoch-11 train-only MiT-B3 checkpoint was tested with three-view TTA and the MiT-only threshold/gate/area recipe on a small held-out set. A fixed random sample (seed 482) selected 12 images with exactly one defect of each of the four classes and 12 clean images, hence 60 images. With four channels that gives 240 pairs, 48 positive and 192 negative. Each class has 12 positive masks in the diagnostic. The summary is useful for examples, with uncertainty dominated by the small artificial sample and its prevalence.

| Example | True area | Pred. area | Intersection | Dice | Observation |
|---|---:|---:|---:|---:|---|
| A, `R9YZ0XDYYD` | 205 | 0 | 0 | 0 | Completely missed a small true region |
| C, `BKG9WQHTOQ` | 28,909 | 6,539 | 6,474 | 0.3653 | Predicted pixels mostly overlapped the truth, while a large portion of the defect was missed |
| D, `E8NEHCR47K` | 2,674 | 2,719 | 2,581 | 0.9572 | Close agreement |

There were **17/192 negative pairs with a nonempty prediction**. Mean positive Dice over the 12 examples per class was **0.438 A, 0.679 B, 0.756 C, 0.782 D**. The report also shows A/B/C/D example overlays extracted from the executed Kaggle notebook, which are based on the reused subset. The two kinds of error evidence serve different purposes.

### Technical lessons and plausible improvements

- The switch from classification toward direct mask supervision matches the actual metric and task. Label integrity and decoding geometry are as important as the backbone.
- Thin or small defects can disappear through downsampling or gate/area filtering. Larger defects can have good precision and poor coverage, which calls for inspecting boundaries and missed extent as well as false-positive areas.
- Class A's tiny median size and class B's low prevalence are different problems. Raising the minimum area can eliminate spurious masks but can also delete valid small regions. Extra class-positive sampling helps the training exposure imbalance without changing the test population.
- B3 and B4 are nearly tied on the logged held-out calibration estimates. Compare prediction complementarity, throughput and VRAM in addition to a tiny validation difference when selecting a blend.
- Calibrate thresholds and blend weights on out-of-fit predictions and use fresh data or repeated folds for an uncertainty estimate. Keep all-data refit metrics clearly labeled. Save exact fold/split IDs, prediction files and checkpoint hashes for a stronger audit trail.
- An actionable extension would compare full strip vs higher-resolution or targeted tiles for small defects under the same split, augmentation and compute budget. Another would compare stable boundary-aware or asymmetric losses under the same evaluation recipe. Neither was demonstrated as an improvement in the recorded final project.

## 11. Artifact map and reproduction without shared weights

| Artifact or path | What it contains or did | Caveat |
|---|---|---|
| `dl-23f3000174-notebook-t32026 (1).ipynb` | Submitted-style Kaggle workflow, EDA, custom model code, training recipe and demo, saved history charts, threshold search, final ensemble, submission and plots | A runnable fresh session needs the dataset and its referenced checkpoint dataset. The saved output provides historic evidence |
| `surfaceguard_local_pipeline.ipynb` | Executed final local workflow, helpers, two final checkpoint loaders, in-sample evaluation, streaming test prediction | Historical `ckpt_final/` directory path and active recipe must match the final files |
| `surfaceguard_local_pipeline(1).ipynb` | Earlier notebook with built-in scratch/B3/B4 recipe and 0.71188 description | The examined copy has no saved outputs. Its defaults do not establish what files were run |
| `train.py`, `common.py`, `models.py` | Local/Modal training entry point, shared data/inference/metric helpers and model construction, named by the local notebooks | Their exact repository versions are not embedded here. The final Kaggle notebook supplies the main training and metric logic |
| `scratch.pt` | Scratch checkpoint resource used in final Kaggle notebook evaluation | A basename alone is insufficient to identify any separately copied file's split and epoch |
| `r34.pt` | Uploaded ResNet-34 checkpoint at epoch 8 | Completed selected W&B R34 result uses epoch 29. The interrupted W&B run `jbsu0ge5` also ended after eight epochs. A checksum-level association was not established |
| `effb3.pt` | EfficientNet-B3 checkpoint name used in earlier local work | Train-only and v2all variants exist. Confirm metadata before comparing its metrics |
| `effb4.pt`, `effb4(1).pt` | Uploaded EfficientNet-B4 checkpoint names. The final executed notebooks require an all-data epoch-24 B4 member | Similar file names do not establish byte identity or provenance |
| `mitb3.pt` / `mitb3_v2.pt` | MiT-B3 final member key in Kaggle / executed local notebook | Expected final refit is epoch 24. Local key `mitb3_v2` refers to the final checkpoint loaded there, despite W&B `mitb3_v2-unet` referring to train-only training |
| `mitb3_trainonly.pt` | Separately trained epoch-11 checkpoint for held-out threshold tuning and diagnostics | Distinct from the all-data refit |
| `scratch_history.csv`, `effb4_history.csv`, `mitb3_history.csv` | Saved histories used by the Kaggle notebook to plot final all-data training curves | Use W&B run-specific histories for a valid held-out comparison |
| `ensemble_report.json` | Separately uploaded intermediate B3/B4 recipe | The executed final local folder refers to a different recipe file with the same basename |
| `sub_v2all.csv` | Earlier 12,000-row prediction file consistent with the intermediate B3/B4 primary recipe | Its masks are archived predictions, not weights or hidden true labels |
| `SurfaceGuard_Project_Report.pdf`, `.docx` | Final six-page report with validated leaderboard score, models, W&B and error analysis | Formal course artifact. This handoff adds detail beyond the page limit |
| `SurfaceGuard_WandB_Run_Audit.csv` | Summary of the 21 W&B records, IDs, split, state, scores and run links | Its content is expanded with full histories in the appendices below |
| `DL GenAI Project Report Guidelines.docx` | Course report structure and requested comparisons and W&B plots | The vision task requires interpreting NLP-specific sections appropriately |

The final Kaggle weights path in the notebook is `/kaggle/input/datasets/mohammadtayyabbhatti/surfaceguard-weights/`. The local notebook looks for competition data at `SG_DATA` or known relative locations and uses `SG_OUT` for outputs. The earlier notebook uses `SG_CKPT` or `ckpt`. The executed final notebook hardcodes `./ckpt_final/`. Verify any override against the actually executed cell. The code loads model-state dictionaries with `torch.load(..., map_location="cpu", weights_only=True)` and then `load_state_dict`. An honest reproduction should preserve the model constructor, training split, preprocessing, precision and calibration contract. Freshly trained weights should be evaluated as a new reproduction rather than assigned the archived scores.

With this Markdown alone, the receiving AI can explain the project, regenerate metric curves from Appendix B, compare checkpoint families and write code for the network/metric/submission pipeline. It can also interpret score differences and evaluate which experiment would be appropriate next. To run actual prediction it must obtain the compatible state dicts or train replacements. For retraining, verify data access, install a compatible PyTorch and segmentation-models-pytorch stack, set seeds, reconstruct the image-level split, run the train-only models, calibrate on out-of-fit predictions, refit only after selection and produce a correctly encoded submission. For reproducing final measurement, ask for the exact checkpoints, split IDs, and numeric execution settings if any of them are absent.

### Source references

- Ronneberger, Fischer and Brox, **U-Net: Convolutional Networks for Biomedical Image Segmentation**. [Paper](https://arxiv.org/abs/1505.04597)
- He et al., **Deep Residual Learning for Image Recognition**. [Paper](https://arxiv.org/abs/1512.03385)
- Tan and Le, **EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks**. [Paper](https://proceedings.mlr.press/v97/tan19a.html)
- Xie et al., **SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers**. [Paper](https://arxiv.org/abs/2105.15203)
- Segmentation Models PyTorch. [Model documentation](https://smp.readthedocs.io/en/latest/models.html)
- Competition results, inspected for the report on 10 December 2026. [Kaggle leaderboard](https://www.kaggle.com/competitions/industrial-surface-defect-detection/leaderboard)
- Executed final competition notebook, Version 7. [Kaggle notebook](https://www.kaggle.com/code/mohammadtayyabbhatti/dl-23f3000174-notebook-t32026?scriptVersionId=376239128)
- Experiment records and histories, retrieved 10 December 2026. [W&B project on Forge](https://forge.coreweave.com/wandb/23f3000174-DL/23f3000174-t32026)

## Appendix A — Complete W&B inventory

The API audit retrieved the project without pagination beyond this page. Every W&B record below is preserved, including equivalent histories and failed attempts. “Best ep.” is the selected epoch from the run summary, while “Peak raw ep.” is derived from epoch rows, including for interrupted runs. Tuned and cross-fit values are summary fields. An em dash marks unlogged data. The summary field `val_score` generally tracks the last recorded epoch. Direct run URLs use the project path and run ID. Access may require enrolment or sign-in.

| Run ID | Display name | State | Fit images | Epochs requested / logged | Best ep. | Peak raw ep. | Peak raw score | Last raw score | Tuned | Cross-fit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [`mbqng2kh`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/mbqng2kh) | `scratch_v2all-unet` | finished | 11393 | 30 / 30 | 30 | 30 | 0.758170 | 0.758170 | 0.771752 | 0.769124 |
| [`cga9r8ex`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/cga9r8ex) | `mitb3_v2all-unet` | finished | 11393 | 24 / 24 | 24 | 24 | 0.860831 | 0.860831 | 0.866081 | 0.864466 |
| [`wt48rq8d`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/wt48rq8d) | `mitb3_v2-unet` | finished | 9114 | 24 / 24 | 11 | 11 | 0.751286 | 0.741006 | 0.765421 | 0.762880 |
| [`6baai1af`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/6baai1af) | `effb4_v2all-unet` | finished | 11393 | 24 / 24 | 24 | 24 | 0.838074 | 0.838074 | 0.843449 | 0.842386 |
| [`97gwoeh8`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/97gwoeh8) | `effb3_v2all-unet` | finished | 11393 | 24 / 24 | 24 | 24 | 0.828054 | 0.828054 | 0.834330 | 0.832657 |
| [`rfnfbxwa`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/rfnfbxwa) | `effb4-unet` | killed | 9114 | 30 / 3 | — | 2 | 0.670462 | 0.656266 | — | — |
| [`jbsu0ge5`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/jbsu0ge5) | `r34-unet` | crashed | 9114 | 30 / 8 | — | 8 | 0.664749 | 0.664749 | — | — |
| [`37kitbkw`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/37kitbkw) | `effb3-unet` | crashed | 9114 | 30 / 4 | — | 4 | 0.681140 | 0.681140 | — | — |
| [`51pjci56`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/51pjci56) | `scratch-unet` | crashed | 9114 | 30 / 7 | — | 7 | 0.606738 | 0.606738 | — | — |
| [`gf2x3x61`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/gf2x3x61) | `effb4-unet` | finished | 9114 | 30 / 30 | 26 | 26 | 0.725132 | 0.724333 | 0.748776 | 0.746515 |
| [`u25u0lo9`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/u25u0lo9) | `r34-unet` | finished | 9114 | 30 / 30 | 29 | 29 | 0.704795 | 0.704589 | 0.728382 | 0.726416 |
| [`1t627wsw`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/1t627wsw) | `effb3-unet` | finished | 9114 | 30 / 30 | 17 | 17 | 0.725160 | 0.717892 | 0.749013 | 0.746445 |
| [`ryyv5aua`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/ryyv5aua) | `effb4-unet` | crashed | 9114 | 30 / 0 | — | — | — | — | — | — |
| [`jc3du16u`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/jc3du16u) | `scratch-unet` | finished | 9114 | 30 / 30 | 30 | 30 | 0.700219 | 0.700219 | 0.726203 | 0.723924 |
| [`myv0np60`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/myv0np60) | `effb3-unet` | crashed | 9114 | 30 / 0 | — | — | — | — | — | — |
| [`chyp4g1j`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/chyp4g1j) | `r34-unet` | crashed | 9114 | 30 / 3 | — | 2 | 0.600963 | 0.588975 | — | — |
| [`mxvw7fjp`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/mxvw7fjp) | `scratch-unet` | crashed | 9114 | 30 / 3 | — | 2 | 0.535732 | 0.468544 | — | — |
| [`hrew2xjy`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/hrew2xjy) | `effb4-unet` | crashed | 9114 | 30 / 12 | — | 11 | 0.710687 | 0.707354 | — | — |
| [`z6wuo369`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/z6wuo369) | `r34-unet` | finished | 9114 | 30 / 30 | 29 | 29 | 0.704795 | 0.704589 | 0.728382 | 0.726416 |
| [`f481be7f`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/f481be7f) | `effb3-unet` | crashed | 9114 | 30 / 20 | — | 17 | 0.725160 | 0.717739 | — | — |
| [`w77ozucc`](https://wandb.ai/23f3000174-DL/23f3000174-t32026/runs/w77ozucc) | `scratch-unet` | finished | 9114 | 30 / 30 | 30 | 30 | 0.700219 | 0.700219 | 0.726203 | 0.723924 |

### Logged runtime and configuration details

Epoch minutes are sums of the logged epoch `seconds` values. Total wall minutes use the run summary's `_runtime` where present. Config columns report what W&B emitted for these fields. Missing flags on the older configs are shown as em dashes. In particular, the split is evidenced by the fit image count even when `all_data` is absent.

| Run ID | EMA | Aug2 | Extra positive draw fraction | All-data flag | Batch | Seed | Epoch minutes | W&B runtime minutes |
|---|---:|---|---:|---|---:|---:|---:|---:|
| `mbqng2kh` | 0.999 | True | 0.300 | True | 16 | 42 | 17.522 | 17.870 |
| `cga9r8ex` | 0.999 | True | 0.300 | True | 16 | 42 | 46.100 | 46.779 |
| `wt48rq8d` | 0.999 | True | 0.300 | False | 16 | 42 | 25.852 | 26.396 |
| `6baai1af` | 0.999 | True | 0.300 | True | 16 | 42 | 35.062 | 35.618 |
| `97gwoeh8` | 0.999 | True | 0.300 | True | 16 | 42 | 26.945 | 27.403 |
| `rfnfbxwa` | — | — | — | — | 16 | 42 | 3.032 | 3.774 |
| `jbsu0ge5` | — | — | — | — | 16 | 42 | 3.128 | 3.537 |
| `37kitbkw` | — | — | — | — | 16 | 42 | 2.943 | 3.633 |
| `51pjci56` | — | — | — | — | 16 | 42 | 3.158 | 3.627 |
| `gf2x3x61` | — | — | — | — | 16 | 42 | 24.473 | 24.901 |
| `u25u0lo9` | — | — | — | — | 16 | 42 | 12.765 | 13.080 |
| `1t627wsw` | — | — | — | — | 16 | 42 | 20.433 | 20.774 |
| `ryyv5aua` | — | — | — | — | 16 | 42 | — | — |
| `jc3du16u` | — | — | — | — | 16 | 42 | 13.520 | 13.781 |
| `myv0np60` | — | — | — | — | 16 | 42 | — | — |
| `chyp4g1j` | — | — | — | — | 16 | 42 | 1.168 | 1.567 |
| `mxvw7fjp` | — | — | — | — | 16 | 42 | 1.370 | 1.835 |
| `hrew2xjy` | — | — | — | — | 16 | 42 | 13.722 | 14.867 |
| `z6wuo369` | — | — | — | — | 16 | 42 | 11.477 | 11.745 |
| `f481be7f` | — | — | — | — | 16 | 42 | 13.742 | 14.448 |
| `w77ozucc` | — | — | — | — | 16 | 42 | 14.022 | 14.281 |

## Appendix B — Epoch histories embedded as CSV

This section embeds **366 epoch rows across the 21 run IDs**. It includes the 144 epoch rows from the five representative held-out runs used for the report comparison, both equivalent-history siblings, all-data histories, and partial histories. Each CSV block is for one run. To plot train-only performance, take the blocks named in section 7 and plot `val_score` and `val_loss` against `epoch`. To show training loss, plot `train_loss`. For a fair comparison keep fit regimes visually separate.

Included are official score, auxiliary macro and mixed scores where logged, the loss curves, Dice per class, pixel and presence statistics, and logged seconds. Numeric values below are rounded to six decimals for portability. Blank cells mean a metric was not logged. The machine-like W&B internal timestamps, environment records and credential-related metadata are omitted. The report and earlier score tables remain the sources for post-processing and external leaderboard numbers.

### `mbqng2kh` — `scratch_v2all-unet`

**State:** finished. **Fit images:** 11393. **Epoch rows:** 30. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,fg_macro,score_macro,score_mix,seconds
1,1.390251,0.993785,0.515208,0.321093,0.996124,0.912182,0,0,0.382371,0.436112,0.990407,0.427628,0.326202,0,0,0.652577,0.652229,0.204621,0.433678,0.474443,36.600000
2,1.071623,0.888337,0.553885,0.374605,0.996939,0.922736,0.041690,0.090291,0.429629,0.505311,0.991826,0.505869,0.462277,0.177936,0.269841,0.691128,0.710204,0.266730,0.478372,0.516129,35.200000
3,0.985991,0.826350,0.580146,0.411725,0.997542,0.924300,0.113441,0.227836,0.454313,0.531877,0.992550,0.544201,0.554539,0.332454,0.404494,0.731207,0.750000,0.331867,0.524245,0.552195,35.300000
4,0.933153,0.779996,0.610148,0.453391,0.997944,0.931857,0.180045,0.263509,0.483224,0.589479,0.993247,0.581357,0.592184,0.401003,0.433333,0.771242,0.763158,0.379064,0.558119,0.584134,35.400000
5,0.892144,0.735957,0.636631,0.490728,0.998312,0.934593,0.268935,0.323039,0.506190,0.624625,0.993751,0.612565,0.628215,0.491954,0.434783,0.787196,0.798928,0.430697,0.594610,0.615620,35.300000
6,0.855245,0.702972,0.649150,0.507533,0.998504,0.941759,0.310407,0.371860,0.520139,0.626800,0.993988,0.625443,0.666509,0.555046,0.503145,0.798582,0.809264,0.457301,0.613988,0.631569,34.900000
7,0.826661,0.677013,0.663248,0.527759,0.998594,0.940977,0.343381,0.432675,0.535636,0.642836,0.994208,0.638982,0.682628,0.567164,0.530120,0.811799,0.821429,0.488632,0.635859,0.649553,35.200000
8,0.801650,0.647130,0.670699,0.537090,0.998826,0.949707,0.360322,0.402816,0.542523,0.660440,0.994532,0.655001,0.709850,0.598698,0.588235,0.822329,0.830137,0.491525,0.638804,0.654751,35.300000
9,0.775502,0.630192,0.678368,0.547541,0.998967,0.952964,0.367974,0.458696,0.549295,0.673112,0.994728,0.666752,0.722639,0.610022,0.598639,0.830713,0.851182,0.512269,0.653678,0.666023,35.100000
10,0.753105,0.611752,0.687056,0.559967,0.998979,0.952834,0.387438,0.487944,0.559494,0.683335,0.994842,0.676756,0.734325,0.630670,0.621622,0.832231,0.852778,0.529553,0.665766,0.676411,34.900000
11,0.730965,0.592169,0.697837,0.575032,0.999049,0.955049,0.396584,0.518560,0.573982,0.700655,0.994987,0.687645,0.746424,0.636752,0.639456,0.848375,0.861111,0.547445,0.678526,0.688182,35.300000
12,0.716458,0.570941,0.707837,0.588921,0.999136,0.957655,0.406679,0.557649,0.589072,0.709418,0.995156,0.698615,0.767024,0.653509,0.684564,0.857653,0.872370,0.565705,0.691586,0.699712,35.100000
13,0.700590,0.553897,0.712966,0.595665,0.999222,0.961564,0.420896,0.553557,0.595547,0.714085,0.995321,0.707756,0.785010,0.681514,0.713287,0.859524,0.885714,0.571021,0.695716,0.704341,34.800000
14,0.697654,0.539471,0.718673,0.603640,0.999259,0.962736,0.429857,0.524747,0.603767,0.727625,0.995419,0.713755,0.798714,0.693512,0.742424,0.861193,0.897727,0.571499,0.696175,0.707424,34.800000
15,0.677454,0.530392,0.720446,0.605896,0.999315,0.964560,0.434551,0.517975,0.608450,0.724185,0.995534,0.719507,0.798767,0.696833,0.732824,0.863394,0.902017,0.571290,0.696222,0.708334,34.800000
16,0.659907,0.518121,0.723653,0.610018,0.999361,0.967687,0.442466,0.510850,0.612428,0.728330,0.995627,0.723946,0.815490,0.707763,0.774194,0.870392,0.909613,0.573518,0.698104,0.710879,34.800000
17,0.638054,0.509001,0.729663,0.618727,0.999382,0.966775,0.454815,0.546201,0.618110,0.737091,0.995725,0.730528,0.816252,0.710407,0.771654,0.869153,0.913793,0.589054,0.708892,0.719277,34.900000
18,0.636563,0.498520,0.733358,0.623811,0.999412,0.968078,0.457275,0.561768,0.623704,0.740676,0.995816,0.735488,0.823150,0.709382,0.793651,0.874704,0.914863,0.595856,0.713789,0.723574,34.800000
19,0.611347,0.486206,0.737773,0.630135,0.999418,0.967948,0.469632,0.567668,0.628718,0.746410,0.995868,0.740008,0.824638,0.724771,0.781250,0.873455,0.919075,0.603107,0.718853,0.728313,34.700000
20,0.605697,0.483384,0.741009,0.634282,0.999458,0.971205,0.471532,0.574575,0.634382,0.747829,0.995944,0.744694,0.831467,0.736597,0.778626,0.882179,0.928467,0.607080,0.721968,0.731489,34.800000
21,0.578910,0.471605,0.744919,0.639787,0.999478,0.971726,0.478597,0.586862,0.637713,0.756314,0.996015,0.748809,0.837242,0.731034,0.800000,0.887701,0.930233,0.614872,0.727478,0.736199,34.800000
22,0.566586,0.457852,0.747985,0.644010,0.999507,0.972769,0.481225,0.591338,0.643037,0.758856,0.996090,0.753286,0.844213,0.748268,0.800000,0.889810,0.938776,0.618614,0.730208,0.739097,35
23,0.557826,0.453686,0.750205,0.646973,0.999517,0.974202,0.477630,0.595812,0.645375,0.767184,0.996136,0.756646,0.846166,0.739535,0.809160,0.895647,0.940320,0.621500,0.732374,0.741289,35.100000
24,0.544406,0.447957,0.751310,0.648493,0.999525,0.974593,0.482733,0.599488,0.644253,0.772379,0.996180,0.759433,0.849833,0.736597,0.824427,0.893541,0.944767,0.624713,0.734664,0.742987,35
25,0.540877,0.438069,0.753546,0.651707,0.999523,0.974463,0.488013,0.608894,0.647918,0.772067,0.996201,0.760685,0.855624,0.749415,0.837209,0.891266,0.944606,0.629223,0.737807,0.745677,35.100000
26,0.528872,0.434064,0.754511,0.652895,0.999541,0.975765,0.493212,0.609918,0.649276,0.770340,0.996234,0.762312,0.861149,0.759907,0.843750,0.895113,0.945827,0.630687,0.738965,0.746738,34.800000
27,0.527354,0.431200,0.755670,0.654354,0.999577,0.977068,0.494615,0.610828,0.650076,0.773518,0.996285,0.764894,0.861746,0.765258,0.834646,0.898325,0.948755,0.632259,0.740204,0.747937,34.900000
28,0.517973,0.429920,0.756302,0.655275,0.999579,0.976938,0.492492,0.611790,0.651762,0.774520,0.996300,0.765907,0.862055,0.759434,0.843750,0.897666,0.947368,0.632641,0.740458,0.748380,34.900000
29,0.516472,0.428835,0.757151,0.656487,0.999580,0.976938,0.489549,0.613988,0.654335,0.774912,0.996308,0.766046,0.861810,0.753555,0.850394,0.900060,0.943231,0.633196,0.740847,0.748999,34.900000
30,0.517147,0.427297,0.758170,0.657981,0.999577,0.976678,0.493361,0.614276,0.655624,0.775653,0.996311,0.766413,0.860915,0.756501,0.843750,0.900179,0.943231,0.634729,0.741893,0.750032,34.800000
```

Selected checkpoint calibration also logged tuned foreground Dice **0.681503**.

### `cga9r8ex` — `mitb3_v2all-unet`

**State:** finished. **Fit images:** 11393. **Epoch rows:** 24. **Configured epochs:** 24.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,fg_macro,score_macro,score_mix,seconds
1,1.114604,0.634698,0.692662,0.570346,0.998826,0.936547,0.321227,0.349963,0.595760,0.707347,0.994563,0.696950,0.695595,0.577963,0.500000,0.839478,0.864939,0.493574,0.638922,0.665792,119.900000
2,0.705508,0.532791,0.735793,0.628946,0.999347,0.956612,0.427498,0.480323,0.637009,0.764221,0.995717,0.750772,0.768056,0.679739,0.603352,0.880799,0.908333,0.577263,0.699615,0.717704,113.100000
3,0.627879,0.474848,0.756771,0.659010,0.999342,0.955961,0.467811,0.535595,0.664306,0.789803,0.996015,0.768438,0.782808,0.692473,0.634731,0.879449,0.924581,0.614379,0.725530,0.741151,112.900000
4,0.561794,0.426989,0.766614,0.670997,0.999629,0.969902,0.472351,0.550168,0.677783,0.802442,0.996516,0.792372,0.817884,0.716895,0.697368,0.902007,0.955267,0.625686,0.734896,0.750755,114.900000
5,0.537315,0.405530,0.775914,0.683657,0.999667,0.974202,0.498548,0.584467,0.686558,0.811884,0.996639,0.799262,0.835674,0.757506,0.717241,0.912552,0.955396,0.645364,0.749109,0.762511,113.900000
6,0.500061,0.380869,0.785969,0.697278,0.999729,0.979283,0.525935,0.595260,0.700326,0.816980,0.996811,0.808700,0.860300,0.790588,0.766917,0.919664,0.964029,0.659625,0.759612,0.772790,114
7,0.475023,0.359860,0.793003,0.707094,0.999765,0.980847,0.530081,0.627246,0.712034,0.821756,0.996980,0.817850,0.867761,0.786885,0.793893,0.927624,0.962644,0.672779,0.768983,0.780993,114.800000
8,0.442263,0.336944,0.804029,0.722552,0.999816,0.982801,0.556650,0.655738,0.727001,0.828972,0.997185,0.829046,0.884923,0.801887,0.833333,0.931969,0.972504,0.692090,0.782706,0.793368,113.300000
9,0.423767,0.326617,0.808523,0.728342,0.999868,0.987101,0.556263,0.668253,0.733994,0.834540,0.997284,0.834530,0.897262,0.821516,0.839695,0.943942,0.983895,0.698263,0.787467,0.797995,117
10,0.402616,0.306302,0.814801,0.737157,0.999882,0.988143,0.569474,0.695285,0.740920,0.841752,0.997388,0.840364,0.907964,0.826087,0.868217,0.949214,0.988338,0.711858,0.797091,0.805946,115.500000
11,0.379130,0.294540,0.819530,0.743434,0.999929,0.991401,0.575478,0.704848,0.747025,0.848012,0.997516,0.847259,0.928487,0.839024,0.928000,0.958587,0.988338,0.718841,0.802314,0.810922,115.100000
12,0.360300,0.279050,0.825873,0.752325,0.999938,0.992573,0.585431,0.726416,0.757128,0.850988,0.997614,0.852941,0.937145,0.859259,0.942149,0.961749,0.985423,0.729991,0.810239,0.818056,114.800000
13,0.346090,0.267165,0.831337,0.759960,0.999953,0.993746,0.598747,0.737004,0.764673,0.854705,0.997692,0.857544,0.939347,0.867830,0.934426,0.965350,0.989781,0.738782,0.816513,0.823925,115
14,0.322675,0.255180,0.836183,0.766636,0.999967,0.995440,0.605976,0.746648,0.771700,0.859646,0.997802,0.863638,0.940838,0.872180,0.926829,0.973138,0.991202,0.745993,0.821732,0.828958,117.500000
15,0.307179,0.246570,0.840107,0.772112,0.999971,0.996352,0.613212,0.752251,0.777230,0.863855,0.997870,0.867410,0.943118,0.879397,0.926829,0.977941,0.988304,0.751637,0.825775,0.832941,115.900000
16,0.294832,0.238013,0.844659,0.778556,0.999974,0.996743,0.628271,0.755074,0.783084,0.866944,0.997933,0.871031,0.947379,0.885572,0.934426,0.979767,0.989751,0.758343,0.830509,0.837584,115.300000
17,0.282311,0.230085,0.849355,0.785208,0.999978,0.997134,0.642105,0.762606,0.789684,0.869021,0.997990,0.874305,0.952199,0.893827,0.942149,0.981618,0.991202,0.765854,0.835807,0.842581,117.600000
18,0.273272,0.224411,0.851761,0.788569,0.999986,0.997655,0.645825,0.770575,0.793386,0.870490,0.998036,0.876854,0.954935,0.898765,0.942149,0.984709,0.994118,0.770069,0.838811,0.845286,115.200000
19,0.262464,0.220547,0.853959,0.791692,0.999981,0.997785,0.651459,0.773693,0.796247,0.872655,0.998066,0.878625,0.954280,0.895522,0.942149,0.985312,0.994135,0.773514,0.841234,0.847597,115.300000
20,0.258217,0.216709,0.856759,0.795654,0.999983,0.998046,0.653856,0.777260,0.801623,0.874289,0.998112,0.881073,0.956511,0.903226,0.942149,0.986536,0.994135,0.776757,0.843531,0.850145,114.800000
21,0.252786,0.212486,0.857797,0.797061,0.999989,0.998567,0.656477,0.780350,0.802771,0.875237,0.998133,0.882457,0.960227,0.910000,0.950000,0.985312,0.995595,0.778709,0.844951,0.851374,114.100000
22,0.248503,0.210360,0.858818,0.798482,0.999991,0.998827,0.658495,0.781402,0.804307,0.876076,0.998149,0.883407,0.960529,0.910000,0.950000,0.986520,0.995595,0.780070,0.845930,0.852374,114.700000
23,0.250308,0.208866,0.859890,0.800013,0.999990,0.998827,0.660232,0.781814,0.806294,0.876588,0.998158,0.883935,0.960684,0.910000,0.950000,0.987140,0.995595,0.781232,0.846743,0.853317,116
24,0.245278,0.207886,0.860831,0.801357,0.999991,0.998827,0.663283,0.782242,0.807634,0.877034,0.998169,0.884505,0.961518,0.912718,0.950000,0.987760,0.995595,0.782548,0.847665,0.854248,115.400000
```

Selected checkpoint calibration also logged tuned foreground Dice **0.808893**.

### `wt48rq8d` — `mitb3_v2-unet`

**State:** finished. **Fit images:** 9114. **Epoch rows:** 24. **Configured epochs:** 24.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,fg_macro,score_macro,score_mix,seconds
1,1.162769,0.684316,0.665180,0.532594,0.998435,0.926775,0.299239,0.169473,0.566516,0.665533,0.993661,0.660422,0.621959,0.507277,0.335484,0.822161,0.822917,0.425190,0.589998,0.627589,66.900000
2,0.732454,0.584900,0.708208,0.591005,0.999100,0.946840,0.410733,0.360994,0.601786,0.721385,0.995133,0.720580,0.717242,0.607843,0.524390,0.849412,0.887324,0.523724,0.661111,0.684659,62.700000
3,0.640197,0.551955,0.727510,0.618041,0.999165,0.950489,0.420126,0.422297,0.632465,0.744513,0.995548,0.737041,0.738242,0.678261,0.528736,0.858627,0.887344,0.554850,0.683277,0.705394,62.600000
4,0.603143,0.535165,0.732444,0.624196,0.999291,0.956482,0.417111,0.435480,0.643760,0.742842,0.995814,0.748110,0.751880,0.659341,0.585987,0.866628,0.895565,0.559798,0.687365,0.709904,65.100000
5,0.556123,0.496489,0.737065,0.629970,0.999324,0.962215,0.424000,0.421038,0.647067,0.757552,0.995968,0.757758,0.775946,0.678984,0.656716,0.863663,0.904422,0.562414,0.689776,0.713421,63.800000
6,0.510901,0.489726,0.741902,0.636651,0.999408,0.963648,0.434964,0.448367,0.654836,0.755113,0.996143,0.765077,0.772351,0.671296,0.630137,0.874927,0.913043,0.573320,0.697570,0.719736,62.800000
7,0.483235,0.477314,0.744756,0.640250,0.999454,0.966906,0.446577,0.463839,0.656358,0.756447,0.996220,0.769693,0.784182,0.703704,0.637681,0.877214,0.918129,0.580805,0.703145,0.723951,63.100000
8,0.449180,0.472540,0.744406,0.639524,0.999528,0.968339,0.457065,0.415894,0.655209,0.758347,0.996329,0.775135,0.776599,0.708920,0.600000,0.875074,0.922401,0.571629,0.696880,0.720643,63.400000
9,0.432883,0.467541,0.748378,0.644821,0.999546,0.970945,0.447050,0.429062,0.662950,0.766005,0.996445,0.781344,0.784838,0.713253,0.620155,0.884661,0.921283,0.576267,0.700390,0.724384,63
10,0.407535,0.458682,0.750233,0.647307,0.999533,0.972117,0.446608,0.446307,0.664624,0.769571,0.996470,0.782271,0.794054,0.708738,0.661417,0.884776,0.921283,0.581777,0.704362,0.727298,64.300000
11,0.381176,0.462303,0.751286,0.648927,0.999587,0.971205,0.430886,0.443259,0.666005,0.783575,0.996557,0.786514,0.787070,0.694377,0.640000,0.880570,0.933333,0.580931,0.703690,0.727488,67
12,0.358397,0.464087,0.748349,0.644325,0.999638,0.973941,0.426113,0.447088,0.663478,0.772551,0.996595,0.785875,0.791667,0.695000,0.661290,0.883693,0.926686,0.577308,0.701437,0.724893,69.800000
13,0.348328,0.462522,0.750234,0.646843,0.999665,0.975114,0.426000,0.450822,0.664496,0.780106,0.996638,0.787181,0.795175,0.705584,0.661157,0.885285,0.928675,0.580356,0.703694,0.726964,68.500000
14,0.331389,0.468020,0.748483,0.644054,0.999689,0.977068,0.428008,0.428416,0.662520,0.775954,0.996654,0.787087,0.795996,0.716495,0.655172,0.884058,0.928258,0.573724,0.699252,0.723867,64.400000
15,0.307772,0.465052,0.747371,0.642478,0.999711,0.976938,0.434723,0.438132,0.659638,0.770192,0.996693,0.787551,0.799366,0.712121,0.678261,0.883777,0.923304,0.575671,0.700606,0.723988,64.200000
16,0.300837,0.469562,0.748110,0.643291,0.999714,0.978632,0.427289,0.427292,0.661712,0.775338,0.996769,0.791044,0.799720,0.718750,0.672566,0.882675,0.924890,0.572908,0.698841,0.723476,66.100000
17,0.288178,0.472638,0.747592,0.642473,0.999728,0.979153,0.434464,0.429068,0.658002,0.775924,0.996798,0.792206,0.800626,0.730570,0.666667,0.883323,0.921944,0.574365,0.699916,0.723754,64.600000
18,0.272880,0.480752,0.744755,0.638307,0.999731,0.979935,0.426571,0.396387,0.655001,0.776574,0.996807,0.792351,0.792791,0.717277,0.648649,0.883292,0.921944,0.563633,0.692483,0.718619,65
19,0.266820,0.483504,0.745717,0.639606,0.999734,0.980456,0.422873,0.407162,0.660110,0.770148,0.996832,0.793265,0.795736,0.716180,0.660714,0.886169,0.919881,0.565073,0.693544,0.719630,66.500000
20,0.261702,0.494990,0.744598,0.638063,0.999737,0.980065,0.417886,0.405299,0.658623,0.770706,0.996838,0.792339,0.794141,0.707124,0.666667,0.882894,0.919881,0.563128,0.692144,0.718371,63.800000
21,0.256459,0.499503,0.743312,0.636110,0.999749,0.980847,0.410494,0.392116,0.657283,0.772786,0.996861,0.793259,0.789351,0.700265,0.648649,0.885185,0.923304,0.558170,0.688753,0.716032,63.400000
22,0.252972,0.505498,0.742501,0.634858,0.999751,0.981498,0.411633,0.381350,0.655224,0.773710,0.996870,0.793569,0.780659,0.704301,0.611111,0.881188,0.926036,0.555479,0.686936,0.714718,63.200000
23,0.247833,0.509167,0.741902,0.633946,0.999755,0.981889,0.409699,0.379282,0.654712,0.772699,0.996873,0.793690,0.783020,0.708108,0.616822,0.881335,0.925816,0.554098,0.686008,0.713955,63.100000
24,0.248389,0.511762,0.741006,0.632685,0.999755,0.981759,0.407779,0.378131,0.653851,0.770872,0.996865,0.793003,0.782501,0.707775,0.616822,0.881188,0.924220,0.552658,0.684988,0.712997,63.800000
```

Selected checkpoint calibration also logged tuned foreground Dice **0.672206**.

### `6baai1af` — `effb4_v2all-unet`

**State:** finished. **Fit images:** 11393. **Epoch rows:** 24. **Configured epochs:** 24.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,fg_macro,score_macro,score_mix,seconds
1,1.250933,0.753705,0.630045,0.480489,0.998481,0.940065,0.241313,0.017364,0.514389,0.635578,0.993617,0.641551,0.576989,0.531469,0.195122,0.804692,0.776675,0.352161,0.540215,0.585130,105.500000
2,0.787676,0.578591,0.702922,0.581691,0.999276,0.958827,0.350310,0.444897,0.593737,0.724145,0.995277,0.726988,0.749453,0.632794,0.600000,0.870504,0.894515,0.528272,0.665528,0.684225,87.600000
3,0.699593,0.520600,0.732170,0.622542,0.999475,0.964951,0.429640,0.476651,0.631557,0.749636,0.995828,0.752918,0.793794,0.719457,0.650307,0.879004,0.926407,0.571871,0.696700,0.714435,88.200000
4,0.647001,0.478689,0.741146,0.633978,0.999640,0.974332,0.444532,0.540536,0.632402,0.774621,0.996143,0.769930,0.823035,0.720183,0.732026,0.899263,0.940666,0.598023,0.715977,0.728562,90.500000
5,0.605840,0.447036,0.759875,0.660647,0.999685,0.974853,0.486582,0.567209,0.658542,0.792841,0.996315,0.780593,0.839144,0.756152,0.738255,0.914044,0.948127,0.626294,0.735828,0.747852,88.100000
6,0.583917,0.424980,0.766225,0.669657,0.999702,0.975244,0.504890,0.561180,0.667529,0.798805,0.996385,0.785814,0.846523,0.742358,0.768116,0.916315,0.959302,0.633101,0.740636,0.753430,87.600000
7,0.555339,0.406632,0.771886,0.677219,0.999652,0.979023,0.503159,0.567837,0.678741,0.803649,0.996476,0.790295,0.857794,0.772093,0.781955,0.920482,0.956647,0.638347,0.744675,0.758280,88.400000
8,0.524781,0.398238,0.775360,0.681567,0.999785,0.983062,0.516951,0.584306,0.679798,0.807693,0.996675,0.800017,0.875515,0.778032,0.828125,0.930887,0.965015,0.647187,0.751294,0.763327,88.900000
9,0.500120,0.373349,0.784460,0.694158,0.999847,0.985798,0.529827,0.592158,0.693334,0.818711,0.996818,0.808288,0.884268,0.799076,0.825397,0.941754,0.970845,0.658507,0.759504,0.771982,88.700000
10,0.469049,0.361297,0.789656,0.701370,0.999868,0.987231,0.537042,0.604115,0.701927,0.821736,0.996960,0.815272,0.893025,0.813953,0.837209,0.947174,0.973761,0.666205,0.765040,0.777348,84.200000
11,0.450558,0.345528,0.796453,0.710867,0.999900,0.988664,0.556422,0.595999,0.712360,0.825992,0.997092,0.822564,0.896786,0.837209,0.818898,0.951444,0.979592,0.672693,0.769732,0.783093,84.700000
12,0.434297,0.332342,0.803619,0.720724,0.999924,0.991270,0.566502,0.635716,0.722869,0.828645,0.997218,0.829700,0.913166,0.844340,0.864000,0.957538,0.986784,0.688433,0.781015,0.792317,85.600000
13,0.417852,0.315975,0.808242,0.727174,0.999944,0.992313,0.567337,0.663234,0.731373,0.829835,0.997294,0.834318,0.924027,0.853774,0.894309,0.961278,0.986745,0.697945,0.787781,0.798012,86.500000
14,0.394957,0.305425,0.813112,0.733925,0.999951,0.993746,0.577284,0.687891,0.737764,0.832132,0.997377,0.838815,0.935929,0.873508,0.919355,0.965560,0.985294,0.708768,0.795502,0.804307,84.900000
15,0.377002,0.293487,0.818062,0.740824,0.999964,0.994919,0.595513,0.695620,0.741869,0.838421,0.997481,0.844030,0.944787,0.896882,0.926829,0.968654,0.986784,0.717856,0.801984,0.810023,84.600000
16,0.362275,0.284433,0.821581,0.745646,0.999971,0.996352,0.602140,0.707026,0.747520,0.838901,0.997536,0.847383,0.949723,0.914425,0.926829,0.972342,0.985294,0.723897,0.806357,0.813969,87.700000
17,0.346520,0.273640,0.826380,0.752350,0.999978,0.997394,0.610565,0.716477,0.754333,0.843750,0.997605,0.851481,0.954266,0.918114,0.934426,0.974831,0.989691,0.731281,0.811632,0.819006,86.600000
18,0.338498,0.267127,0.829923,0.757430,0.999980,0.997264,0.617540,0.721496,0.758450,0.849956,0.997655,0.854064,0.952933,0.908189,0.934426,0.977914,0.991202,0.736861,0.815525,0.822724,88
19,0.329528,0.265421,0.830859,0.758691,0.999985,0.997785,0.620035,0.726679,0.760159,0.848640,0.997661,0.853977,0.956818,0.913580,0.942149,0.980392,0.991150,0.738878,0.816990,0.823925,86.600000
20,0.319575,0.261948,0.833167,0.761970,0.999985,0.997915,0.622342,0.730070,0.764807,0.849230,0.997694,0.855827,0.956488,0.918114,0.934426,0.982263,0.991150,0.741612,0.818917,0.826042,86.200000
21,0.312373,0.257778,0.835642,0.765448,0.999988,0.998306,0.624527,0.733244,0.768959,0.851965,0.997723,0.857433,0.960227,0.913580,0.950000,0.984691,0.992636,0.744674,0.821100,0.828371,86.400000
22,0.312185,0.253162,0.836678,0.766910,0.999988,0.998436,0.622953,0.734644,0.771557,0.852630,0.997732,0.858137,0.960847,0.915423,0.950000,0.985330,0.992636,0.745446,0.821654,0.829166,88.100000
23,0.306523,0.251590,0.837279,0.767768,0.999989,0.998436,0.625342,0.735261,0.772166,0.853166,0.997746,0.858840,0.962190,0.920792,0.950000,0.985330,0.992636,0.746484,0.822380,0.829830,85.700000
24,0.305009,0.250949,0.838074,0.768904,0.999989,0.998436,0.626135,0.735476,0.773890,0.853274,0.997778,0.861116,0.960377,0.920792,0.942149,0.985933,0.992636,0.747194,0.822877,0.830476,84.400000
```

Selected checkpoint calibration also logged tuned foreground Dice **0.776600**.

### `97gwoeh8` — `effb3_v2all-unet`

**State:** finished. **Fit images:** 11393. **Epoch rows:** 24. **Configured epochs:** 24.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,fg_macro,score_macro,score_mix,seconds
1,1.228630,0.732011,0.650116,0.514208,0.998080,0.905537,0.304102,0.258008,0.533970,0.646721,0.993335,0.631923,0.620309,0.533821,0.367347,0.794624,0.785445,0.435700,0.595160,0.622638,86.600000
2,0.799564,0.592871,0.701800,0.580782,0.999131,0.954267,0.339614,0.413863,0.601297,0.714657,0.995056,0.716113,0.745544,0.646081,0.593548,0.855835,0.886713,0.517358,0.657403,0.679602,67.600000
3,0.717568,0.537762,0.726285,0.615139,0.999348,0.958176,0.424105,0.445916,0.621564,0.751563,0.995678,0.745739,0.773265,0.672414,0.631579,0.870987,0.918079,0.560787,0.688238,0.707261,67
4,0.662009,0.487998,0.741626,0.636457,0.999488,0.962085,0.458897,0.502676,0.639012,0.767120,0.995964,0.761234,0.816923,0.696721,0.773723,0.881517,0.915730,0.591926,0.710454,0.726040,67
5,0.620447,0.459742,0.754406,0.653551,0.999584,0.970033,0.475282,0.550510,0.654933,0.781808,0.996194,0.774475,0.834632,0.749436,0.754967,0.900417,0.933709,0.615633,0.727863,0.741134,66
6,0.593420,0.444533,0.757857,0.658189,0.999626,0.971987,0.482379,0.561135,0.657434,0.788916,0.996333,0.782107,0.831832,0.736607,0.745098,0.909091,0.936530,0.622466,0.732850,0.745353,67.100000
7,0.570089,0.423526,0.767198,0.670799,0.999727,0.976938,0.497394,0.569345,0.673459,0.792628,0.996580,0.794231,0.859636,0.756152,0.814286,0.922236,0.945869,0.633206,0.740884,0.754041,66
8,0.538313,0.407953,0.771749,0.677067,0.999758,0.978502,0.507382,0.603243,0.675912,0.800606,0.996699,0.800325,0.860487,0.758929,0.808511,0.923641,0.950867,0.646786,0.750552,0.761150,65.900000
9,0.522184,0.395621,0.776693,0.684038,0.999752,0.979153,0.511833,0.601387,0.684252,0.807512,0.996726,0.803313,0.864868,0.753880,0.817518,0.929921,0.958153,0.651246,0.753738,0.765215,64.600000
10,0.498280,0.389314,0.780430,0.689152,0.999757,0.980717,0.528045,0.610731,0.686338,0.812097,0.996734,0.804818,0.871451,0.760440,0.826087,0.936849,0.962428,0.659303,0.759535,0.769982,66.700000
11,0.474106,0.370794,0.788466,0.700044,0.999801,0.984756,0.543963,0.622162,0.697777,0.818403,0.996873,0.811929,0.893513,0.802721,0.861538,0.942980,0.966811,0.670576,0.767839,0.778153,65.800000
12,0.452697,0.353664,0.795415,0.709523,0.999867,0.987752,0.559269,0.632880,0.707195,0.824122,0.997013,0.819622,0.911527,0.820046,0.903226,0.948923,0.973913,0.680867,0.775355,0.785385,65.800000
13,0.443157,0.341925,0.801945,0.718731,0.999898,0.988534,0.567849,0.654594,0.717838,0.827982,0.997176,0.827658,0.919786,0.838710,0.912000,0.951623,0.976812,0.692066,0.783279,0.792612,68.100000
14,0.421678,0.333063,0.805302,0.723395,0.999907,0.989446,0.568504,0.658561,0.724845,0.829686,0.997225,0.830546,0.922139,0.843823,0.912000,0.955990,0.976744,0.695399,0.785705,0.795504,67.700000
15,0.400881,0.322666,0.807812,0.726864,0.999920,0.990228,0.575300,0.670829,0.726352,0.834138,0.997316,0.835243,0.920703,0.855792,0.896000,0.957108,0.973913,0.701655,0.790165,0.798988,67.600000
16,0.385675,0.309575,0.812593,0.733278,0.999947,0.993094,0.585061,0.679768,0.732737,0.838044,0.997390,0.839229,0.933535,0.867470,0.919355,0.966237,0.981077,0.708902,0.795531,0.804062,66
17,0.376986,0.299421,0.816308,0.738604,0.999946,0.992964,0.586869,0.685477,0.739280,0.842602,0.997427,0.841756,0.936175,0.878641,0.919355,0.966993,0.979710,0.713557,0.798776,0.807542,66.400000
18,0.367467,0.292261,0.819598,0.743133,0.999954,0.994137,0.597365,0.693198,0.743156,0.844339,0.997504,0.845729,0.944067,0.896386,0.928000,0.969325,0.982558,0.719515,0.803065,0.811331,67.400000
19,0.356691,0.285482,0.822302,0.746921,0.999958,0.994658,0.600596,0.699475,0.747804,0.845959,0.997554,0.848493,0.945635,0.892683,0.935484,0.971814,0.982558,0.723459,0.805878,0.814090,67.300000
20,0.349701,0.281039,0.824563,0.750131,0.999962,0.994788,0.603348,0.703630,0.751868,0.847240,0.997595,0.850662,0.947973,0.893204,0.943089,0.973039,0.982558,0.726521,0.808036,0.816300,66.400000
21,0.339333,0.278363,0.825431,0.751334,0.999963,0.995049,0.603631,0.705420,0.753666,0.847488,0.997623,0.852060,0.947053,0.897561,0.934426,0.973668,0.982558,0.727551,0.808783,0.817107,66.500000
22,0.339695,0.274975,0.826632,0.752936,0.999969,0.995831,0.604801,0.707622,0.755588,0.848483,0.997644,0.853302,0.949831,0.898263,0.942149,0.974924,0.983988,0.729124,0.809963,0.818298,65.500000
23,0.334354,0.273212,0.827201,0.753748,0.999970,0.995831,0.605469,0.707615,0.756580,0.849107,0.997653,0.853776,0.949831,0.898263,0.942149,0.974924,0.983988,0.729693,0.810362,0.818781,65.300000
24,0.333584,0.272043,0.828054,0.754929,0.999974,0.996091,0.606186,0.708787,0.758096,0.849778,0.997667,0.854593,0.951909,0.903704,0.942149,0.974924,0.986861,0.730712,0.811102,0.819578,66.400000
```

Selected checkpoint calibration also logged tuned foreground Dice **0.763949**.

### `rfnfbxwa` — `effb4-unet`

**State:** killed. **Fit images:** 9114. **Epoch rows:** 3. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.281880,0.822015,0.611254,0.455484,0.998166,0.927818,0.192106,0.025290,0.482347,0.636666,0.992885,0.602875,0.536665,0.481572,0.155556,0.769054,0.740476,70.200000
2,0.795267,0.640080,0.670462,0.535872,0.999168,0.955179,0.328227,0.289766,0.554450,0.667807,0.995067,0.696581,0.685302,0.563758,0.481752,0.838554,0.857143,57.400000
3,0.686572,0.664481,0.656266,0.514024,0.999118,0.966254,0.246906,0.258674,0.532854,0.684622,0.994635,0.678978,0.666372,0.569733,0.408163,0.827502,0.860088,54.300000
```

### `jbsu0ge5` — `r34-unet`

**State:** crashed. **Fit images:** 9114. **Epoch rows:** 8. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.207271,0.884713,0.548848,0.362954,0.998460,0.950879,0.177831,0.119946,0.413408,0.403667,0.992510,0.511306,0.541865,0.392371,0.356589,0.756962,0.661538,24.100000
2,0.885682,0.786320,0.600963,0.437970,0.998106,0.947622,0.254653,0.191838,0.481053,0.495791,0.993201,0.577407,0.598191,0.508159,0.356589,0.770254,0.757764,23.300000
3,0.815732,0.828965,0.588975,0.425273,0.993290,0.926254,0.156496,0.259695,0.482738,0.487748,0.985564,0.441786,0.569927,0.412811,0.357542,0.752859,0.756494,23.300000
4,0.781622,0.735084,0.613026,0.454790,0.997336,0.952052,0.259582,0.245979,0.446232,0.637066,0.992364,0.576378,0.635753,0.537859,0.500000,0.765870,0.739282,23.300000
5,0.742534,0.662211,0.648606,0.504225,0.998961,0.958567,0.251770,0.289640,0.552192,0.588191,0.994297,0.669351,0.660781,0.539326,0.443038,0.820633,0.840125,23.300000
6,0.719760,0.660891,0.644963,0.499087,0.998856,0.958306,0.328521,0.197501,0.532842,0.581436,0.994450,0.649734,0.653883,0.565789,0.412371,0.815884,0.821485,23.300000
7,0.720692,0.693621,0.645494,0.500939,0.998287,0.951792,0.298144,0.022844,0.555436,0.586427,0.993644,0.637883,0.572740,0.542289,0.119403,0.800000,0.829268,23.300000
8,0.677670,0.630307,0.664749,0.527061,0.998968,0.960130,0.305518,0.284677,0.552704,0.650150,0.994699,0.685160,0.670787,0.578249,0.436620,0.829476,0.838802,23.800000
```

### `37kitbkw` — `effb3-unet`

**State:** crashed. **Fit images:** 9114. **Epoch rows:** 4. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.259544,0.760280,0.620158,0.465705,0.998639,0.944365,0.200189,0.150929,0.493894,0.623797,0.993807,0.623453,0.628125,0.496042,0.418301,0.794343,0.803815,55.100000
2,0.794245,0.660826,0.653338,0.512208,0.998846,0.950228,0.313315,0.271330,0.537727,0.621011,0.994388,0.671164,0.671379,0.549550,0.468966,0.809859,0.857143,40.400000
3,0.701162,0.643575,0.672109,0.539249,0.998708,0.948925,0.298883,0.384389,0.580706,0.620187,0.994396,0.665717,0.683260,0.593407,0.453202,0.819344,0.867089,40.500000
4,0.654171,0.611040,0.681140,0.550386,0.999413,0.959870,0.387546,0.264576,0.552011,0.701987,0.995631,0.710607,0.706001,0.573585,0.528302,0.853659,0.868458,40.600000
```

### `51pjci56` — `scratch-unet`

**State:** crashed. **Fit images:** 9114. **Epoch rows:** 7. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.427982,1.136814,0.437059,0.205679,0.996819,0.937199,0,0,0.273591,0.210639,0.989408,0.286856,0.274161,0,0,0.606383,0.490260,27.800000
2,1.088210,0.978342,0.535732,0.357294,0.993474,0.869316,0,0.122652,0.401513,0.520156,0.987853,0.382586,0.391645,0,0.300518,0.666667,0.599395,27
3,1.003309,1.003652,0.468544,0.249068,0.995283,0.951401,0.086222,0.142953,0.354233,0.119314,0.987500,0.354161,0.386373,0.268041,0.271186,0.682190,0.324074,27
4,0.956382,0.856510,0.560930,0.382094,0.997551,0.939544,0.109051,0.133190,0.420576,0.508127,0.991990,0.524149,0.533925,0.315789,0.379310,0.730510,0.710089,26.900000
5,0.912551,0.806798,0.562699,0.380847,0.999028,0.962997,0.138600,0.169995,0.424029,0.469152,0.993927,0.550744,0.558068,0.371134,0.387755,0.738500,0.734884,27
6,0.865401,0.803799,0.602657,0.442852,0.998418,0.929772,0.263463,0.323746,0.442261,0.579506,0.993302,0.548203,0.621484,0.488421,0.490066,0.770087,0.737361,26.900000
7,0.836511,0.817575,0.606738,0.452756,0.994453,0.909186,0.245222,0.168766,0.486966,0.554120,0.988791,0.464211,0.566499,0.450237,0.404494,0.775439,0.635827,26.900000
```

### `gf2x3x61` — `effb4-unet`

**State:** finished. **Fit images:** 9114. **Epoch rows:** 30. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.281880,0.822015,0.611254,0.455484,0.998166,0.927818,0.192106,0.025290,0.482347,0.636666,0.992885,0.602875,0.536665,0.481572,0.155556,0.769054,0.740476,62.900000
2,0.795267,0.640080,0.670462,0.535872,0.999168,0.955179,0.328227,0.289766,0.554450,0.667807,0.995067,0.696581,0.685302,0.563758,0.481752,0.838554,0.857143,48.400000
3,0.686572,0.664481,0.656266,0.514024,0.999118,0.966254,0.246906,0.258674,0.532854,0.684622,0.994635,0.678978,0.666372,0.569733,0.408163,0.827502,0.860088,48.400000
4,0.636573,0.608529,0.687108,0.557623,0.999559,0.968599,0.325425,0.200793,0.594515,0.681553,0.995753,0.727124,0.690976,0.585859,0.436782,0.850356,0.890909,48.500000
5,0.594614,0.599612,0.674875,0.540001,0.999417,0.969902,0.325398,0.379513,0.584537,0.598322,0.995417,0.706523,0.699380,0.592040,0.509804,0.853400,0.842276,48.300000
6,0.556525,0.608827,0.685309,0.556197,0.999272,0.961173,0.310296,0.220904,0.571009,0.737752,0.995441,0.720048,0.671242,0.526559,0.433962,0.859433,0.865014,48.400000
7,0.525665,0.584374,0.695109,0.569725,0.999358,0.964300,0.328963,0.227829,0.596591,0.720353,0.995630,0.734146,0.685336,0.600496,0.413793,0.857491,0.869565,48.400000
8,0.486194,0.571630,0.699825,0.576652,0.998888,0.963909,0.384432,0.343209,0.604447,0.674411,0.994782,0.703536,0.730873,0.642336,0.547009,0.849650,0.884498,48.200000
9,0.472177,0.539500,0.701163,0.576739,0.999674,0.975114,0.374044,0.341316,0.597698,0.697872,0.996048,0.748865,0.747252,0.633663,0.590476,0.862431,0.902439,48.400000
10,0.443254,0.547722,0.710132,0.589314,0.999656,0.976808,0.419695,0.401788,0.591523,0.725689,0.996011,0.750105,0.762882,0.689487,0.592000,0.860952,0.909091,48.200000
11,0.418914,0.557467,0.710687,0.591064,0.999568,0.970293,0.358881,0.410905,0.610862,0.723423,0.996234,0.755295,0.743331,0.613811,0.612903,0.851401,0.895210,48.100000
12,0.392967,0.544499,0.707354,0.585310,0.999651,0.977068,0.411715,0.328678,0.596380,0.715679,0.996061,0.754029,0.759467,0.665105,0.609524,0.870006,0.893233,48.300000
13,0.380624,0.537738,0.707991,0.587027,0.999429,0.971857,0.389500,0.311528,0.620062,0.683327,0.995935,0.746545,0.741342,0.668367,0.560748,0.855263,0.880989,48.200000
14,0.360957,0.541103,0.722097,0.606803,0.999640,0.974072,0.442332,0.310355,0.626568,0.717899,0.996390,0.765688,0.757526,0.665169,0.591837,0.874459,0.898638,48.200000
15,0.348614,0.549492,0.713732,0.594286,0.999667,0.977980,0.425880,0.396559,0.592855,0.740502,0.996425,0.766590,0.775819,0.682135,0.660714,0.855101,0.905325,48.400000
16,0.339125,0.533175,0.717289,0.599407,0.999659,0.977720,0.368387,0.319506,0.622136,0.742377,0.996308,0.765464,0.756437,0.657754,0.597938,0.866831,0.903226,48.100000
17,0.318588,0.534122,0.718459,0.600571,0.999744,0.981107,0.394273,0.344551,0.620189,0.730990,0.996543,0.772376,0.766670,0.666667,0.615385,0.866044,0.918587,48.200000
18,0.304080,0.560990,0.717242,0.599425,0.999688,0.977068,0.374442,0.347483,0.620328,0.737814,0.996429,0.767710,0.745596,0.616188,0.590476,0.868812,0.906907,49
19,0.294412,0.551841,0.721006,0.604548,0.999665,0.978893,0.374817,0.340247,0.633394,0.729165,0.996415,0.768657,0.754828,0.639785,0.594059,0.877751,0.907716,49.400000
20,0.279926,0.554800,0.717580,0.599378,0.999719,0.980717,0.351191,0.342549,0.626532,0.738330,0.996501,0.770806,0.753770,0.627119,0.601942,0.868974,0.917044,48.500000
21,0.272421,0.575273,0.719202,0.601765,0.999737,0.980195,0.373249,0.327269,0.628497,0.732560,0.996607,0.772994,0.755257,0.655827,0.571429,0.869994,0.923780,48.700000
22,0.265174,0.560655,0.721451,0.604900,0.999748,0.980717,0.360890,0.355419,0.631015,0.742353,0.996596,0.776056,0.760615,0.644809,0.603774,0.877085,0.916793,48.400000
23,0.253980,0.566455,0.722184,0.605931,0.999738,0.980847,0.353200,0.313394,0.634928,0.749916,0.996649,0.776261,0.748394,0.637119,0.560000,0.874769,0.921687,49
24,0.254452,0.578790,0.719560,0.602064,0.999760,0.981629,0.357664,0.315832,0.632466,0.736254,0.996599,0.777805,0.752870,0.644809,0.574257,0.875622,0.916793,48.900000
25,0.246072,0.574574,0.725113,0.610184,0.999758,0.980326,0.373223,0.343989,0.638506,0.740971,0.996681,0.778398,0.763779,0.650273,0.609524,0.878528,0.916793,48.300000
26,0.242246,0.561015,0.725132,0.610192,0.999759,0.980456,0.371408,0.359822,0.635465,0.746528,0.996668,0.778849,0.768553,0.652406,0.622642,0.878863,0.920301,48.400000
27,0.239076,0.564951,0.722738,0.606834,0.999738,0.980065,0.361136,0.338573,0.637208,0.738602,0.996627,0.777295,0.760151,0.646739,0.601942,0.875384,0.916540,48.500000
28,0.240622,0.563291,0.723631,0.607954,0.999763,0.981107,0.378432,0.330068,0.634154,0.741286,0.996665,0.778726,0.763648,0.647215,0.607843,0.878563,0.920973,48.300000
29,0.237504,0.560430,0.724031,0.608508,0.999757,0.981238,0.373797,0.343962,0.634851,0.742319,0.996653,0.778808,0.762974,0.654155,0.601942,0.879257,0.916540,48.800000
30,0.237955,0.565465,0.724333,0.608974,0.999767,0.980977,0.367201,0.340273,0.635905,0.746599,0.996678,0.779027,0.760806,0.643052,0.601942,0.879555,0.918675,48.600000
```

Selected checkpoint calibration also logged tuned foreground Dice **0.646926**.

### `u25u0lo9` — `r34-unet`

**State:** finished. **Fit images:** 9114. **Epoch rows:** 30. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.207271,0.884713,0.548848,0.362954,0.998460,0.950879,0.177831,0.119946,0.413408,0.403667,0.992510,0.511306,0.541865,0.392371,0.356589,0.756962,0.661538,26.500000
2,0.885682,0.786320,0.600963,0.437970,0.998106,0.947622,0.254653,0.191838,0.481053,0.495791,0.993201,0.577407,0.598191,0.508159,0.356589,0.770254,0.757764,25.700000
3,0.815732,0.828965,0.588975,0.425273,0.993290,0.926254,0.156496,0.259695,0.482738,0.487748,0.985564,0.441786,0.569927,0.412811,0.357542,0.752859,0.756494,25.500000
4,0.781622,0.735084,0.613026,0.454790,0.997336,0.952052,0.259582,0.245979,0.446232,0.637066,0.992364,0.576378,0.635753,0.537859,0.500000,0.765870,0.739282,25.200000
5,0.742534,0.662211,0.648606,0.504225,0.998961,0.958567,0.251770,0.289640,0.552192,0.588191,0.994297,0.669351,0.660781,0.539326,0.443038,0.820633,0.840125,25.700000
6,0.719760,0.660891,0.644963,0.499087,0.998856,0.958306,0.328521,0.197501,0.532842,0.581436,0.994450,0.649734,0.653883,0.565789,0.412371,0.815884,0.821485,25.600000
7,0.720692,0.693621,0.645494,0.500939,0.998287,0.951792,0.298144,0.022844,0.555436,0.586427,0.993644,0.637883,0.572740,0.542289,0.119403,0.800000,0.829268,25.500000
8,0.677670,0.630307,0.664749,0.527061,0.998968,0.960130,0.305518,0.284677,0.552704,0.650150,0.994699,0.685160,0.670787,0.578249,0.436620,0.829476,0.838802,25.400000
9,0.654477,0.657526,0.642658,0.494757,0.999295,0.964691,0.300537,0.314015,0.523191,0.582542,0.995291,0.677981,0.660417,0.551220,0.447059,0.815584,0.827804,26
10,0.627673,0.694467,0.645627,0.502503,0.998690,0.941368,0.323418,0.297148,0.493363,0.675352,0.994418,0.657075,0.626338,0.503906,0.422360,0.798658,0.780427,25.300000
11,0.603894,0.649526,0.670813,0.536491,0.999344,0.954007,0.311270,0.262417,0.571714,0.644772,0.995389,0.695633,0.658362,0.491150,0.451128,0.836625,0.854545,25.800000
12,0.581667,0.613631,0.670002,0.533738,0.999258,0.965342,0.339152,0.304784,0.563147,0.628295,0.995144,0.693020,0.694773,0.572748,0.512821,0.835490,0.858034,26
13,0.565980,0.610245,0.676729,0.543541,0.998907,0.964691,0.336388,0.300071,0.574172,0.645779,0.994723,0.684104,0.703808,0.584906,0.528000,0.846483,0.855842,25.300000
14,0.542658,0.593807,0.677795,0.544514,0.999267,0.967818,0.324541,0.350898,0.577557,0.639886,0.995317,0.697998,0.705476,0.602597,0.519084,0.840438,0.859784,25.900000
15,0.526164,0.582135,0.681274,0.549086,0.999425,0.970293,0.308981,0.366707,0.573168,0.676585,0.995639,0.722014,0.713582,0.578378,0.578512,0.839875,0.857562,25.500000
16,0.509501,0.568891,0.688649,0.559838,0.999446,0.968730,0.342017,0.281218,0.583950,0.690923,0.995616,0.721703,0.707036,0.635417,0.481481,0.844093,0.867153,25.200000
17,0.489938,0.582567,0.680665,0.547846,0.999478,0.972769,0.332290,0.349375,0.576606,0.651592,0.995531,0.711972,0.719705,0.630208,0.533333,0.850248,0.865031,25.400000
18,0.469130,0.573422,0.691153,0.562584,0.999556,0.974332,0.334975,0.389167,0.583345,0.688504,0.995743,0.727855,0.719449,0.616216,0.518519,0.855155,0.887906,25.400000
19,0.457590,0.573123,0.695055,0.568502,0.999462,0.972117,0.349759,0.324383,0.590520,0.698832,0.995663,0.730640,0.724613,0.615385,0.542373,0.856079,0.884615,26.400000
20,0.436017,0.561469,0.697410,0.571550,0.999456,0.974332,0.328279,0.384966,0.601011,0.688929,0.995832,0.733594,0.728406,0.610080,0.566667,0.866005,0.870871,26.100000
21,0.426354,0.574096,0.690954,0.561786,0.999528,0.977980,0.338607,0.254568,0.601744,0.663528,0.995885,0.737577,0.697444,0.625995,0.415094,0.869565,0.879121,25.600000
22,0.411747,0.574025,0.695934,0.569166,0.999508,0.976156,0.320412,0.250271,0.604653,0.699932,0.995890,0.738045,0.700386,0.617143,0.437500,0.858013,0.888889,25.700000
23,0.401170,0.560992,0.703016,0.579782,0.999522,0.972638,0.372842,0.290981,0.599553,0.716277,0.995903,0.741060,0.727771,0.656642,0.490909,0.860308,0.903226,25.500000
24,0.387958,0.572193,0.696932,0.570689,0.999560,0.975375,0.341500,0.288612,0.592439,0.715254,0.996069,0.742809,0.707545,0.628726,0.457143,0.859638,0.884672,25.200000
25,0.377603,0.562308,0.700340,0.575193,0.999536,0.977980,0.335404,0.304308,0.599311,0.718714,0.996032,0.746991,0.719828,0.622951,0.482143,0.869457,0.904762,25
26,0.369199,0.565165,0.700144,0.575311,0.999510,0.975244,0.352111,0.309120,0.600298,0.705405,0.995998,0.741342,0.720757,0.630728,0.504673,0.855734,0.891892,25.100000
27,0.364199,0.564502,0.704091,0.581195,0.999498,0.973550,0.350004,0.323419,0.608319,0.709663,0.995999,0.744806,0.725511,0.624000,0.527273,0.859241,0.891530,25.100000
28,0.366955,0.567386,0.703462,0.579950,0.999537,0.975896,0.353077,0.267638,0.609911,0.708933,0.996080,0.746494,0.709602,0.625668,0.450980,0.864167,0.897590,25.100000
29,0.363052,0.565380,0.704795,0.581817,0.999539,0.976156,0.352557,0.325033,0.605056,0.718197,0.996093,0.747760,0.728705,0.630435,0.522523,0.862454,0.899408,25.100000
30,0.359558,0.566362,0.704589,0.581602,0.999520,0.975635,0.353945,0.314617,0.606514,0.714836,0.996047,0.747279,0.724610,0.624000,0.513761,0.864228,0.896450,25.100000
```

Selected checkpoint calibration also logged tuned foreground Dice **0.619776**.

### `1t627wsw` — `effb3-unet`

**State:** finished. **Fit images:** 9114. **Epoch rows:** 30. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.259544,0.760280,0.620158,0.465705,0.998639,0.944365,0.200189,0.150929,0.493894,0.623797,0.993807,0.623453,0.628125,0.496042,0.418301,0.794343,0.803815,50.800000
2,0.794245,0.660826,0.653338,0.512208,0.998846,0.950228,0.313315,0.271330,0.537727,0.621011,0.994388,0.671164,0.671379,0.549550,0.468966,0.809859,0.857143,40.700000
3,0.701162,0.643575,0.672109,0.539249,0.998708,0.948925,0.298883,0.384389,0.580706,0.620187,0.994396,0.665717,0.683260,0.593407,0.453202,0.819344,0.867089,40.900000
4,0.654171,0.611040,0.681140,0.550386,0.999413,0.959870,0.387546,0.264576,0.552011,0.701987,0.995631,0.710607,0.706001,0.573585,0.528302,0.853659,0.868458,40.800000
5,0.615555,0.607517,0.674712,0.540742,0.999271,0.963388,0.337217,0.408553,0.566342,0.632254,0.995188,0.706133,0.703559,0.600496,0.497354,0.847375,0.869010,40.500000
6,0.572339,0.564269,0.705325,0.584737,0.999461,0.961173,0.379469,0.370319,0.604985,0.705331,0.995670,0.729724,0.742994,0.629371,0.598639,0.862559,0.881406,40.400000
7,0.544127,0.595288,0.691413,0.565630,0.999116,0.956482,0.343953,0.381431,0.583250,0.697323,0.995133,0.708920,0.721531,0.576112,0.594595,0.834711,0.880707,41.100000
8,0.510020,0.557997,0.699866,0.576068,0.999507,0.967166,0.424091,0.397525,0.593829,0.662360,0.995700,0.734456,0.751833,0.635556,0.641221,0.857317,0.873239,41.300000
9,0.485049,0.560252,0.691292,0.562887,0.999645,0.973420,0.365175,0.336252,0.578242,0.692690,0.996106,0.741969,0.734928,0.627160,0.571429,0.849591,0.891530,40.200000
10,0.467366,0.579301,0.683356,0.552940,0.999341,0.964300,0.409491,0.259361,0.573184,0.649080,0.995578,0.716717,0.690359,0.558416,0.500000,0.848948,0.854071,40.200000
11,0.444887,0.534386,0.714365,0.596852,0.999521,0.966645,0.381442,0.345461,0.617353,0.730055,0.996089,0.752488,0.744070,0.642157,0.586207,0.854427,0.893491,40.300000
12,0.422693,0.538362,0.709511,0.590179,0.999452,0.964951,0.397644,0.332320,0.601780,0.731467,0.996059,0.752623,0.730500,0.621444,0.550459,0.854357,0.895742,40.200000
13,0.406904,0.539967,0.720169,0.604276,0.999689,0.972378,0.372075,0.403590,0.620156,0.749822,0.996289,0.763354,0.746555,0.642857,0.555556,0.876084,0.911722,40.200000
14,0.387021,0.554733,0.712784,0.594050,0.999596,0.970293,0.386984,0.411976,0.609640,0.720990,0.996192,0.755206,0.750825,0.655172,0.583942,0.860281,0.903904,40.300000
15,0.369004,0.526909,0.716333,0.598013,0.999692,0.977850,0.403667,0.385771,0.600141,0.754754,0.996455,0.770545,0.780655,0.681592,0.672897,0.862745,0.905386,40.600000
16,0.359597,0.531562,0.720834,0.605428,0.999634,0.971075,0.401497,0.400599,0.620175,0.736598,0.996161,0.761322,0.756041,0.666667,0.585366,0.860060,0.912072,40.200000
17,0.344807,0.531210,0.725160,0.611280,0.999674,0.973290,0.402662,0.388573,0.627518,0.745131,0.996463,0.769832,0.763746,0.645783,0.619469,0.868017,0.921713,40.300000
18,0.331883,0.532295,0.719349,0.602247,0.999762,0.978241,0.395284,0.380791,0.622167,0.725994,0.996595,0.772258,0.761773,0.659847,0.601770,0.878320,0.907154,40.200000
19,0.319222,0.550631,0.713963,0.594457,0.999701,0.979023,0.390058,0.336988,0.603020,0.750450,0.996401,0.765904,0.756238,0.648241,0.590476,0.870783,0.915452,40.300000
20,0.306838,0.547534,0.717739,0.600024,0.999686,0.977850,0.373636,0.393162,0.621990,0.728443,0.996470,0.770999,0.766457,0.650919,0.631579,0.873691,0.909639,40.400000
21,0.294798,0.545034,0.717604,0.599521,0.999731,0.979935,0.362207,0.342398,0.616089,0.757042,0.996533,0.773764,0.751887,0.624339,0.596154,0.876106,0.910949,42.600000
22,0.292113,0.551272,0.717137,0.599085,0.999704,0.978371,0.380989,0.372371,0.618719,0.731518,0.996445,0.771159,0.762341,0.646154,0.623853,0.874378,0.904977,40.700000
23,0.280456,0.549513,0.723234,0.607887,0.999709,0.977720,0.384303,0.352687,0.628079,0.747692,0.996550,0.774533,0.759622,0.654731,0.598131,0.882972,0.902655,40.300000
24,0.278078,0.549251,0.720023,0.602919,0.999736,0.980326,0.365809,0.383416,0.623894,0.742815,0.996580,0.776757,0.758507,0.639118,0.612613,0.873204,0.909091,40.200000
25,0.269772,0.557621,0.717939,0.599900,0.999755,0.980586,0.364749,0.407993,0.619685,0.736330,0.996649,0.777137,0.761800,0.646240,0.620690,0.873362,0.906907,40.200000
26,0.265701,0.554123,0.718472,0.600623,0.999758,0.980847,0.377018,0.372653,0.614786,0.749883,0.996598,0.776606,0.760329,0.644156,0.605505,0.875237,0.916418,40.300000
27,0.265521,0.551835,0.718280,0.600365,0.999765,0.980717,0.374101,0.392918,0.615606,0.744942,0.996629,0.777276,0.765655,0.648794,0.625000,0.872407,0.916418,40.200000
28,0.263001,0.552680,0.717419,0.599083,0.999753,0.981107,0.373656,0.351493,0.621143,0.734175,0.996620,0.777163,0.756198,0.650538,0.590476,0.874139,0.909639,40.900000
29,0.261052,0.548868,0.718989,0.601401,0.999747,0.980586,0.372833,0.361841,0.624145,0.735357,0.996619,0.777693,0.755986,0.644986,0.592593,0.875622,0.910741,40.600000
30,0.260822,0.548932,0.717892,0.599773,0.999763,0.980977,0.368938,0.354939,0.621923,0.737559,0.996649,0.777939,0.755452,0.648649,0.590476,0.873046,0.909639,40.100000
```

Selected checkpoint calibration also logged tuned foreground Dice **0.650198**.

### `ryyv5aua` — `effb4-unet`

**State:** crashed. **Fit images:** 9114. **Epoch rows:** 0. **Configured epochs:** 30.

W&B returned no epoch rows for this record.

### `jc3du16u` — `scratch-unet`

**State:** finished. **Fit images:** 9114. **Epoch rows:** 30. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.427982,1.136814,0.437059,0.205679,0.996819,0.937199,0,0,0.273591,0.210639,0.989408,0.286856,0.274161,0,0,0.606383,0.490260,27.800000
2,1.088210,0.978342,0.535732,0.357294,0.993474,0.869316,0,0.122652,0.401513,0.520156,0.987853,0.382586,0.391645,0,0.300518,0.666667,0.599395,27
3,1.003309,1.003652,0.468544,0.249068,0.995283,0.951401,0.086222,0.142953,0.354233,0.119314,0.987500,0.354161,0.386373,0.268041,0.271186,0.682190,0.324074,27
4,0.956382,0.856510,0.560930,0.382094,0.997551,0.939544,0.109051,0.133190,0.420576,0.508127,0.991990,0.524149,0.533925,0.315789,0.379310,0.730510,0.710089,27.200000
5,0.912551,0.806798,0.562699,0.380847,0.999028,0.962997,0.138600,0.169995,0.424029,0.469152,0.993927,0.550744,0.558068,0.371134,0.387755,0.738500,0.734884,27
6,0.865401,0.803799,0.602657,0.442852,0.998418,0.929772,0.263463,0.323746,0.442261,0.579506,0.993302,0.548203,0.621484,0.488421,0.490066,0.770087,0.737361,27
7,0.836511,0.817575,0.606738,0.452756,0.994453,0.909186,0.245222,0.168766,0.486966,0.554120,0.988791,0.464211,0.566499,0.450237,0.404494,0.775439,0.635827,27
8,0.807033,0.814477,0.603261,0.447481,0.996506,0.907231,0.294168,0.120395,0.438900,0.625138,0.991198,0.522688,0.546909,0.500000,0.303797,0.770482,0.613358,27
9,0.782193,0.772426,0.605649,0.445832,0.998386,0.938893,0.358013,0.175376,0.461270,0.514100,0.993404,0.567312,0.591592,0.458805,0.355140,0.777421,0.775000,27
10,0.752668,0.703561,0.659631,0.526440,0.997894,0.915440,0.303888,0.363490,0.552315,0.634978,0.993214,0.609933,0.640404,0.524229,0.489510,0.769958,0.777920,27
11,0.729169,0.694082,0.660513,0.526615,0.998368,0.922085,0.335608,0.379391,0.551858,0.613849,0.993869,0.623253,0.669901,0.537074,0.541667,0.768017,0.832845,27
12,0.704601,0.756819,0.628265,0.483032,0.998076,0.905277,0.363241,0.372285,0.488849,0.565145,0.993453,0.604313,0.590053,0.406736,0.398058,0.788608,0.766810,27
13,0.695186,0.691911,0.648713,0.506289,0.998588,0.945928,0.311241,0.308870,0.532896,0.602052,0.994153,0.630397,0.662393,0.575107,0.453901,0.814159,0.806405,27
14,0.690991,0.675373,0.653750,0.512080,0.999142,0.954658,0.311158,0.304368,0.532143,0.629138,0.994822,0.658385,0.686864,0.530021,0.557692,0.822738,0.837004,27
15,0.665469,0.659494,0.647968,0.501929,0.999180,0.967818,0.330112,0.114956,0.513279,0.654517,0.994926,0.662321,0.640448,0.605459,0.317073,0.823834,0.815427,27
16,0.652151,0.646787,0.670965,0.537749,0.998761,0.947883,0.359541,0.217533,0.566589,0.640139,0.994538,0.648338,0.679949,0.614679,0.449438,0.826548,0.829132,27.100000
17,0.621297,0.626335,0.675912,0.543997,0.999350,0.952443,0.366679,0.355235,0.553706,0.667479,0.995244,0.671673,0.709765,0.647619,0.513514,0.833918,0.844011,27
18,0.597044,0.626029,0.683324,0.554570,0.999079,0.953094,0.345266,0.337463,0.567470,0.695826,0.994912,0.668282,0.707853,0.622222,0.531250,0.850264,0.827676,27
19,0.580866,0.622376,0.671792,0.536688,0.999250,0.962606,0.334278,0.333942,0.541064,0.691382,0.995115,0.677298,0.714666,0.608911,0.560000,0.841516,0.848238,27
20,0.566554,0.601900,0.679364,0.547333,0.999461,0.963388,0.384489,0.353699,0.577686,0.613075,0.995450,0.685734,0.728130,0.623025,0.578512,0.853397,0.857585,27
21,0.544041,0.591870,0.690384,0.563725,0.999205,0.959349,0.344669,0.371945,0.584597,0.687361,0.995290,0.695909,0.741133,0.639798,0.616667,0.845708,0.862360,27
22,0.529059,0.577214,0.692598,0.566466,0.999316,0.962085,0.361591,0.357659,0.582983,0.694726,0.995497,0.705523,0.730246,0.636145,0.581197,0.850120,0.853521,27
23,0.514704,0.574812,0.696226,0.572372,0.999260,0.957134,0.394468,0.324763,0.601012,0.661676,0.995365,0.695953,0.758397,0.645455,0.673267,0.842462,0.872404,27.100000
24,0.502716,0.582781,0.688947,0.560514,0.999418,0.967036,0.356830,0.352918,0.585509,0.667468,0.995548,0.701997,0.753455,0.631841,0.655172,0.852361,0.874446,27
25,0.497289,0.575776,0.692413,0.565254,0.999506,0.968339,0.373725,0.365667,0.579750,0.688231,0.995712,0.707790,0.745667,0.633907,0.615385,0.858013,0.875362,27
26,0.485509,0.569300,0.694048,0.567362,0.999523,0.969902,0.380257,0.319822,0.583350,0.692800,0.995761,0.712713,0.759496,0.650602,0.641509,0.859574,0.886297,27
27,0.480264,0.569914,0.699677,0.576202,0.999398,0.964560,0.389801,0.353116,0.589268,0.703695,0.995619,0.711774,0.760048,0.655814,0.642857,0.856462,0.885057,27
28,0.480654,0.564767,0.699601,0.575918,0.999427,0.965733,0.394310,0.343236,0.589370,0.701228,0.995662,0.714425,0.757621,0.668258,0.626087,0.859701,0.876437,27
29,0.475132,0.563880,0.697893,0.573036,0.999472,0.968730,0.392824,0.346845,0.587420,0.694032,0.995714,0.714597,0.764766,0.668269,0.642857,0.859375,0.888563,27
30,0.469556,0.565697,0.700219,0.576377,0.999475,0.968599,0.400512,0.342011,0.584189,0.711891,0.995758,0.717996,0.763058,0.671429,0.636364,0.859052,0.885387,27
```

Selected checkpoint calibration also logged tuned foreground Dice **0.620812**.

### `myv0np60` — `effb3-unet`

**State:** crashed. **Fit images:** 9114. **Epoch rows:** 0. **Configured epochs:** 30.

W&B returned no epoch rows for this record.

### `chyp4g1j` — `r34-unet`

**State:** crashed. **Fit images:** 9114. **Epoch rows:** 3. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.207271,0.884713,0.548848,0.362954,0.998460,0.950879,0.177831,0.119946,0.413408,0.403667,0.992510,0.511306,0.541865,0.392371,0.356589,0.756962,0.661538,23.900000
2,0.885682,0.786320,0.600963,0.437970,0.998106,0.947622,0.254653,0.191838,0.481053,0.495791,0.993201,0.577407,0.598191,0.508159,0.356589,0.770254,0.757764,23.100000
3,0.815732,0.828965,0.588975,0.425273,0.993290,0.926254,0.156496,0.259695,0.482738,0.487748,0.985564,0.441786,0.569927,0.412811,0.357542,0.752859,0.756494,23.100000
```

### `mxvw7fjp` — `scratch-unet`

**State:** crashed. **Fit images:** 9114. **Epoch rows:** 3. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.427982,1.136814,0.437059,0.205679,0.996819,0.937199,0,0,0.273591,0.210639,0.989408,0.286856,0.274161,0,0,0.606383,0.490260,27.800000
2,1.088210,0.978342,0.535732,0.357294,0.993474,0.869316,0,0.122652,0.401513,0.520156,0.987853,0.382586,0.391645,0,0.300518,0.666667,0.599395,27.100000
3,1.003309,1.003652,0.468544,0.249068,0.995283,0.951401,0.086222,0.142953,0.354233,0.119314,0.987500,0.354161,0.386373,0.268041,0.271186,0.682190,0.324074,27.300000
```

### `hrew2xjy` — `effb4-unet`

**State:** crashed. **Fit images:** 9114. **Epoch rows:** 12. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.281880,0.822015,0.611254,0.455484,0.998166,0.927818,0.192106,0.025290,0.482347,0.636666,0.992885,0.602875,0.536665,0.481572,0.155556,0.769054,0.740476,85.200000
2,0.795267,0.640080,0.670462,0.535872,0.999168,0.955179,0.328227,0.289766,0.554450,0.667807,0.995067,0.696581,0.685302,0.563758,0.481752,0.838554,0.857143,73.600000
3,0.686572,0.664481,0.656266,0.514024,0.999118,0.966254,0.246906,0.258674,0.532854,0.684622,0.994635,0.678978,0.666372,0.569733,0.408163,0.827502,0.860088,70
4,0.636573,0.608529,0.687108,0.557623,0.999559,0.968599,0.325425,0.200793,0.594515,0.681553,0.995753,0.727124,0.690976,0.585859,0.436782,0.850356,0.890909,67.500000
5,0.594614,0.599612,0.674875,0.540001,0.999417,0.969902,0.325398,0.379513,0.584537,0.598322,0.995417,0.706523,0.699380,0.592040,0.509804,0.853400,0.842276,65.200000
6,0.556525,0.608827,0.685309,0.556197,0.999272,0.961173,0.310296,0.220904,0.571009,0.737752,0.995441,0.720048,0.671242,0.526559,0.433962,0.859433,0.865014,66
7,0.525665,0.584374,0.695109,0.569725,0.999358,0.964300,0.328963,0.227829,0.596591,0.720353,0.995630,0.734146,0.685336,0.600496,0.413793,0.857491,0.869565,65.700000
8,0.486194,0.571630,0.699825,0.576652,0.998888,0.963909,0.384432,0.343209,0.604447,0.674411,0.994782,0.703536,0.730873,0.642336,0.547009,0.849650,0.884498,69.400000
9,0.472177,0.539500,0.701163,0.576739,0.999674,0.975114,0.374044,0.341316,0.597698,0.697872,0.996048,0.748865,0.747252,0.633663,0.590476,0.862431,0.902439,70.100000
10,0.443254,0.547722,0.710132,0.589314,0.999656,0.976808,0.419695,0.401788,0.591523,0.725689,0.996011,0.750105,0.762882,0.689487,0.592000,0.860952,0.909091,65.500000
11,0.418914,0.557467,0.710687,0.591064,0.999568,0.970293,0.358881,0.410905,0.610862,0.723423,0.996234,0.755295,0.743331,0.613811,0.612903,0.851401,0.895210,62.100000
12,0.392967,0.544499,0.707354,0.585310,0.999651,0.977068,0.411715,0.328678,0.596380,0.715679,0.996061,0.754029,0.759467,0.665105,0.609524,0.870006,0.893233,63
```

### `z6wuo369` — `r34-unet`

**State:** finished. **Fit images:** 9114. **Epoch rows:** 30. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.207271,0.884713,0.548848,0.362954,0.998460,0.950879,0.177831,0.119946,0.413408,0.403667,0.992510,0.511306,0.541865,0.392371,0.356589,0.756962,0.661538,24.500000
2,0.885682,0.786320,0.600963,0.437970,0.998106,0.947622,0.254653,0.191838,0.481053,0.495791,0.993201,0.577407,0.598191,0.508159,0.356589,0.770254,0.757764,23.400000
3,0.815732,0.828965,0.588975,0.425273,0.993290,0.926254,0.156496,0.259695,0.482738,0.487748,0.985564,0.441786,0.569927,0.412811,0.357542,0.752859,0.756494,23
4,0.781622,0.735084,0.613026,0.454790,0.997336,0.952052,0.259582,0.245979,0.446232,0.637066,0.992364,0.576378,0.635753,0.537859,0.500000,0.765870,0.739282,22.900000
5,0.742534,0.662211,0.648606,0.504225,0.998961,0.958567,0.251770,0.289640,0.552192,0.588191,0.994297,0.669351,0.660781,0.539326,0.443038,0.820633,0.840125,22.900000
6,0.719760,0.660891,0.644963,0.499087,0.998856,0.958306,0.328521,0.197501,0.532842,0.581436,0.994450,0.649734,0.653883,0.565789,0.412371,0.815884,0.821485,22.900000
7,0.720692,0.693621,0.645494,0.500939,0.998287,0.951792,0.298144,0.022844,0.555436,0.586427,0.993644,0.637883,0.572740,0.542289,0.119403,0.800000,0.829268,22.800000
8,0.677670,0.630307,0.664749,0.527061,0.998968,0.960130,0.305518,0.284677,0.552704,0.650150,0.994699,0.685160,0.670787,0.578249,0.436620,0.829476,0.838802,22.900000
9,0.654477,0.657526,0.642658,0.494757,0.999295,0.964691,0.300537,0.314015,0.523191,0.582542,0.995291,0.677981,0.660417,0.551220,0.447059,0.815584,0.827804,23.100000
10,0.627673,0.694467,0.645627,0.502503,0.998690,0.941368,0.323418,0.297148,0.493363,0.675352,0.994418,0.657075,0.626338,0.503906,0.422360,0.798658,0.780427,23
11,0.603894,0.649526,0.670813,0.536491,0.999344,0.954007,0.311270,0.262417,0.571714,0.644772,0.995389,0.695633,0.658362,0.491150,0.451128,0.836625,0.854545,23.100000
12,0.581667,0.613631,0.670002,0.533738,0.999258,0.965342,0.339152,0.304784,0.563147,0.628295,0.995144,0.693020,0.694773,0.572748,0.512821,0.835490,0.858034,23
13,0.565980,0.610245,0.676729,0.543541,0.998907,0.964691,0.336388,0.300071,0.574172,0.645779,0.994723,0.684104,0.703808,0.584906,0.528000,0.846483,0.855842,22.700000
14,0.542658,0.593807,0.677795,0.544514,0.999267,0.967818,0.324541,0.350898,0.577557,0.639886,0.995317,0.697998,0.705476,0.602597,0.519084,0.840438,0.859784,22.700000
15,0.526164,0.582135,0.681274,0.549086,0.999425,0.970293,0.308981,0.366707,0.573168,0.676585,0.995639,0.722014,0.713582,0.578378,0.578512,0.839875,0.857562,22.800000
16,0.509501,0.568891,0.688649,0.559838,0.999446,0.968730,0.342017,0.281218,0.583950,0.690923,0.995616,0.721703,0.707036,0.635417,0.481481,0.844093,0.867153,22.800000
17,0.489938,0.582567,0.680665,0.547846,0.999478,0.972769,0.332290,0.349375,0.576606,0.651592,0.995531,0.711972,0.719705,0.630208,0.533333,0.850248,0.865031,22.900000
18,0.469130,0.573422,0.691153,0.562584,0.999556,0.974332,0.334975,0.389167,0.583345,0.688504,0.995743,0.727855,0.719449,0.616216,0.518519,0.855155,0.887906,23
19,0.457590,0.573123,0.695055,0.568502,0.999462,0.972117,0.349759,0.324383,0.590520,0.698832,0.995663,0.730640,0.724613,0.615385,0.542373,0.856079,0.884615,23.200000
20,0.436017,0.561469,0.697410,0.571550,0.999456,0.974332,0.328279,0.384966,0.601011,0.688929,0.995832,0.733594,0.728406,0.610080,0.566667,0.866005,0.870871,22.800000
21,0.426354,0.574096,0.690954,0.561786,0.999528,0.977980,0.338607,0.254568,0.601744,0.663528,0.995885,0.737577,0.697444,0.625995,0.415094,0.869565,0.879121,22.700000
22,0.411747,0.574025,0.695934,0.569166,0.999508,0.976156,0.320412,0.250271,0.604653,0.699932,0.995890,0.738045,0.700386,0.617143,0.437500,0.858013,0.888889,22.900000
23,0.401170,0.560992,0.703016,0.579782,0.999522,0.972638,0.372842,0.290981,0.599553,0.716277,0.995903,0.741060,0.727771,0.656642,0.490909,0.860308,0.903226,22.800000
24,0.387958,0.572193,0.696932,0.570689,0.999560,0.975375,0.341500,0.288612,0.592439,0.715254,0.996069,0.742809,0.707545,0.628726,0.457143,0.859638,0.884672,23
25,0.377603,0.562308,0.700340,0.575193,0.999536,0.977980,0.335404,0.304308,0.599311,0.718714,0.996032,0.746991,0.719828,0.622951,0.482143,0.869457,0.904762,22.900000
26,0.369199,0.565165,0.700144,0.575311,0.999510,0.975244,0.352111,0.309120,0.600298,0.705405,0.995998,0.741342,0.720757,0.630728,0.504673,0.855734,0.891892,22.700000
27,0.364199,0.564502,0.704091,0.581195,0.999498,0.973550,0.350004,0.323419,0.608319,0.709663,0.995999,0.744806,0.725511,0.624000,0.527273,0.859241,0.891530,22.900000
28,0.366955,0.567386,0.703462,0.579950,0.999537,0.975896,0.353077,0.267638,0.609911,0.708933,0.996080,0.746494,0.709602,0.625668,0.450980,0.864167,0.897590,22.700000
29,0.363052,0.565380,0.704795,0.581817,0.999539,0.976156,0.352557,0.325033,0.605056,0.718197,0.996093,0.747760,0.728705,0.630435,0.522523,0.862454,0.899408,22.800000
30,0.359558,0.566362,0.704589,0.581602,0.999520,0.975635,0.353945,0.314617,0.606514,0.714836,0.996047,0.747279,0.724610,0.624000,0.513761,0.864228,0.896450,22.800000
```

Selected checkpoint calibration also logged tuned foreground Dice **0.619776**.

### `f481be7f` — `effb3-unet`

**State:** crashed. **Fit images:** 9114. **Epoch rows:** 20. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.259544,0.760280,0.620158,0.465705,0.998639,0.944365,0.200189,0.150929,0.493894,0.623797,0.993807,0.623453,0.628125,0.496042,0.418301,0.794343,0.803815,55.600000
2,0.794245,0.660826,0.653338,0.512208,0.998846,0.950228,0.313315,0.271330,0.537727,0.621011,0.994388,0.671164,0.671379,0.549550,0.468966,0.809859,0.857143,40.300000
3,0.701162,0.643575,0.672109,0.539249,0.998708,0.948925,0.298883,0.384389,0.580706,0.620187,0.994396,0.665717,0.683260,0.593407,0.453202,0.819344,0.867089,40.700000
4,0.654171,0.611040,0.681140,0.550386,0.999413,0.959870,0.387546,0.264576,0.552011,0.701987,0.995631,0.710607,0.706001,0.573585,0.528302,0.853659,0.868458,40.800000
5,0.615555,0.607517,0.674712,0.540742,0.999271,0.963388,0.337217,0.408553,0.566342,0.632254,0.995188,0.706133,0.703559,0.600496,0.497354,0.847375,0.869010,40.400000
6,0.572339,0.564269,0.705325,0.584737,0.999461,0.961173,0.379469,0.370319,0.604985,0.705331,0.995670,0.729724,0.742994,0.629371,0.598639,0.862559,0.881406,40.600000
7,0.544127,0.595288,0.691413,0.565630,0.999116,0.956482,0.343953,0.381431,0.583250,0.697323,0.995133,0.708920,0.721531,0.576112,0.594595,0.834711,0.880707,40.400000
8,0.510020,0.557997,0.699866,0.576068,0.999507,0.967166,0.424091,0.397525,0.593829,0.662360,0.995700,0.734456,0.751833,0.635556,0.641221,0.857317,0.873239,40.400000
9,0.485049,0.560252,0.691292,0.562887,0.999645,0.973420,0.365175,0.336252,0.578242,0.692690,0.996106,0.741969,0.734928,0.627160,0.571429,0.849591,0.891530,40.600000
10,0.467366,0.579301,0.683356,0.552940,0.999341,0.964300,0.409491,0.259361,0.573184,0.649080,0.995578,0.716717,0.690359,0.558416,0.500000,0.848948,0.854071,40.500000
11,0.444887,0.534386,0.714365,0.596852,0.999521,0.966645,0.381442,0.345461,0.617353,0.730055,0.996089,0.752488,0.744070,0.642157,0.586207,0.854427,0.893491,40.600000
12,0.422693,0.538362,0.709511,0.590179,0.999452,0.964951,0.397644,0.332320,0.601780,0.731467,0.996059,0.752623,0.730500,0.621444,0.550459,0.854357,0.895742,40.800000
13,0.406904,0.539967,0.720169,0.604276,0.999689,0.972378,0.372075,0.403590,0.620156,0.749822,0.996289,0.763354,0.746555,0.642857,0.555556,0.876084,0.911722,40.300000
14,0.387021,0.554733,0.712784,0.594050,0.999596,0.970293,0.386984,0.411976,0.609640,0.720990,0.996192,0.755206,0.750825,0.655172,0.583942,0.860281,0.903904,40.200000
15,0.369004,0.526909,0.716333,0.598013,0.999692,0.977850,0.403667,0.385771,0.600141,0.754754,0.996455,0.770545,0.780655,0.681592,0.672897,0.862745,0.905386,40.500000
16,0.359597,0.531562,0.720834,0.605428,0.999634,0.971075,0.401497,0.400599,0.620175,0.736598,0.996161,0.761322,0.756041,0.666667,0.585366,0.860060,0.912072,40.300000
17,0.344807,0.531210,0.725160,0.611280,0.999674,0.973290,0.402662,0.388573,0.627518,0.745131,0.996463,0.769832,0.763746,0.645783,0.619469,0.868017,0.921713,40.400000
18,0.331883,0.532295,0.719349,0.602247,0.999762,0.978241,0.395284,0.380791,0.622167,0.725994,0.996595,0.772258,0.761773,0.659847,0.601770,0.878320,0.907154,40.400000
19,0.319222,0.550631,0.713963,0.594457,0.999701,0.979023,0.390058,0.336988,0.603020,0.750450,0.996401,0.765904,0.756238,0.648241,0.590476,0.870783,0.915452,40.300000
20,0.306838,0.547534,0.717739,0.600024,0.999686,0.977850,0.373636,0.393162,0.621990,0.728443,0.996470,0.770999,0.766457,0.650919,0.631579,0.873691,0.909639,40.400000
```

### `w77ozucc` — `scratch-unet`

**State:** finished. **Fit images:** 9114. **Epoch rows:** 30. **Configured epochs:** 30.

```csv
epoch,train_loss,val_loss,val_score,val_fg_dice,val_fp_score,val_empty_acc,val_dice_a,val_dice_b,val_dice_c,val_dice_d,val_pixel_acc,val_pixel_f1,val_presence_macro_f1,val_presence_f1_a,val_presence_f1_b,val_presence_f1_c,val_presence_f1_d,seconds
1,1.427982,1.136814,0.437059,0.205679,0.996819,0.937199,0,0,0.273591,0.210639,0.989408,0.286856,0.274161,0,0,0.606383,0.490260,28.500000
2,1.088210,0.978342,0.535732,0.357294,0.993474,0.869316,0,0.122652,0.401513,0.520156,0.987853,0.382586,0.391645,0,0.300518,0.666667,0.599395,27.700000
3,1.003309,1.003652,0.468544,0.249068,0.995283,0.951401,0.086222,0.142953,0.354233,0.119314,0.987500,0.354161,0.386373,0.268041,0.271186,0.682190,0.324074,27.900000
4,0.956382,0.856510,0.560930,0.382094,0.997551,0.939544,0.109051,0.133190,0.420576,0.508127,0.991990,0.524149,0.533925,0.315789,0.379310,0.730510,0.710089,27.900000
5,0.912551,0.806798,0.562699,0.380847,0.999028,0.962997,0.138600,0.169995,0.424029,0.469152,0.993927,0.550744,0.558068,0.371134,0.387755,0.738500,0.734884,28
6,0.865401,0.803799,0.602657,0.442852,0.998418,0.929772,0.263463,0.323746,0.442261,0.579506,0.993302,0.548203,0.621484,0.488421,0.490066,0.770087,0.737361,27.900000
7,0.836511,0.817575,0.606738,0.452756,0.994453,0.909186,0.245222,0.168766,0.486966,0.554120,0.988791,0.464211,0.566499,0.450237,0.404494,0.775439,0.635827,28
8,0.807033,0.814477,0.603261,0.447481,0.996506,0.907231,0.294168,0.120395,0.438900,0.625138,0.991198,0.522688,0.546909,0.500000,0.303797,0.770482,0.613358,28
9,0.782193,0.772426,0.605649,0.445832,0.998386,0.938893,0.358013,0.175376,0.461270,0.514100,0.993404,0.567312,0.591592,0.458805,0.355140,0.777421,0.775000,28.100000
10,0.752668,0.703561,0.659631,0.526440,0.997894,0.915440,0.303888,0.363490,0.552315,0.634978,0.993214,0.609933,0.640404,0.524229,0.489510,0.769958,0.777920,28
11,0.729169,0.694082,0.660513,0.526615,0.998368,0.922085,0.335608,0.379391,0.551858,0.613849,0.993869,0.623253,0.669901,0.537074,0.541667,0.768017,0.832845,28
12,0.704601,0.756819,0.628265,0.483032,0.998076,0.905277,0.363241,0.372285,0.488849,0.565145,0.993453,0.604313,0.590053,0.406736,0.398058,0.788608,0.766810,28
13,0.695186,0.691911,0.648713,0.506289,0.998588,0.945928,0.311241,0.308870,0.532896,0.602052,0.994153,0.630397,0.662393,0.575107,0.453901,0.814159,0.806405,28
14,0.690991,0.675373,0.653750,0.512080,0.999142,0.954658,0.311158,0.304368,0.532143,0.629138,0.994822,0.658385,0.686864,0.530021,0.557692,0.822738,0.837004,28.100000
15,0.665469,0.659494,0.647968,0.501929,0.999180,0.967818,0.330112,0.114956,0.513279,0.654517,0.994926,0.662321,0.640448,0.605459,0.317073,0.823834,0.815427,28.100000
16,0.652151,0.646787,0.670965,0.537749,0.998761,0.947883,0.359541,0.217533,0.566589,0.640139,0.994538,0.648338,0.679949,0.614679,0.449438,0.826548,0.829132,28.100000
17,0.621297,0.626335,0.675912,0.543997,0.999350,0.952443,0.366679,0.355235,0.553706,0.667479,0.995244,0.671673,0.709765,0.647619,0.513514,0.833918,0.844011,28
18,0.597044,0.626029,0.683324,0.554570,0.999079,0.953094,0.345266,0.337463,0.567470,0.695826,0.994912,0.668282,0.707853,0.622222,0.531250,0.850264,0.827676,28.100000
19,0.580866,0.622376,0.671792,0.536688,0.999250,0.962606,0.334278,0.333942,0.541064,0.691382,0.995115,0.677298,0.714666,0.608911,0.560000,0.841516,0.848238,28.100000
20,0.566554,0.601900,0.679364,0.547333,0.999461,0.963388,0.384489,0.353699,0.577686,0.613075,0.995450,0.685734,0.728130,0.623025,0.578512,0.853397,0.857585,28
21,0.544041,0.591870,0.690384,0.563725,0.999205,0.959349,0.344669,0.371945,0.584597,0.687361,0.995290,0.695909,0.741133,0.639798,0.616667,0.845708,0.862360,28.200000
22,0.529059,0.577214,0.692598,0.566466,0.999316,0.962085,0.361591,0.357659,0.582983,0.694726,0.995497,0.705523,0.730246,0.636145,0.581197,0.850120,0.853521,28
23,0.514704,0.574812,0.696226,0.572372,0.999260,0.957134,0.394468,0.324763,0.601012,0.661676,0.995365,0.695953,0.758397,0.645455,0.673267,0.842462,0.872404,28.100000
24,0.502716,0.582781,0.688947,0.560514,0.999418,0.967036,0.356830,0.352918,0.585509,0.667468,0.995548,0.701997,0.753455,0.631841,0.655172,0.852361,0.874446,27.900000
25,0.497289,0.575776,0.692413,0.565254,0.999506,0.968339,0.373725,0.365667,0.579750,0.688231,0.995712,0.707790,0.745667,0.633907,0.615385,0.858013,0.875362,28
26,0.485509,0.569300,0.694048,0.567362,0.999523,0.969902,0.380257,0.319822,0.583350,0.692800,0.995761,0.712713,0.759496,0.650602,0.641509,0.859574,0.886297,28
27,0.480264,0.569914,0.699677,0.576202,0.999398,0.964560,0.389801,0.353116,0.589268,0.703695,0.995619,0.711774,0.760048,0.655814,0.642857,0.856462,0.885057,28
28,0.480654,0.564767,0.699601,0.575918,0.999427,0.965733,0.394310,0.343236,0.589370,0.701228,0.995662,0.714425,0.757621,0.668258,0.626087,0.859701,0.876437,28.300000
29,0.475132,0.563880,0.697893,0.573036,0.999472,0.968730,0.392824,0.346845,0.587420,0.694032,0.995714,0.714597,0.764766,0.668269,0.642857,0.859375,0.888563,28
30,0.469556,0.565697,0.700219,0.576377,0.999475,0.968599,0.400512,0.342011,0.584189,0.711891,0.995758,0.717996,0.763058,0.671429,0.636364,0.859052,0.885387,28.300000
```

Selected checkpoint calibration also logged tuned foreground Dice **0.620812**.

## Appendix C — Intermediate B3/B4 ensemble candidates

These are the candidate scores recorded by the earlier JSON. They precede the final B4/MiT-B3 iteration. They use the candidate search's own calibration and scoring context.

| Candidate | Weights in member order | Mixed | Pooled | Macro | Fg Dice | Macro Fg Dice | Empty accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| effb3 | 1.000000 | 0.726285 | 0.746880 | 0.705690 | 0.647210 | 0.588368 | 0.939544 |
| effb4 | 1.000000 | 0.722684 | 0.746216 | 0.699152 | 0.643249 | 0.576015 | 0.960261 |
| effb3+effb4 | 0.500000, 0.500000 | 0.733378 | 0.756015 | 0.710741 | 0.658950 | 0.594272 | 0.948534 |
| effb3+effb4 w:0.44/0.56 | 0.437298, 0.562702 | 0.730111 | 0.753401 | 0.706820 | 0.655098 | 0.588553 | 0.949316 |
| effb3+effb4 w:0.29/0.71 | 0.287539, 0.712461 | 0.728966 | 0.752450 | 0.705483 | 0.654035 | 0.586939 | 0.947362 |
| effb3+effb4 w:0.49/0.51 | 0.488125, 0.511875 | 0.733465 | 0.756135 | 0.710795 | 0.659064 | 0.594293 | 0.948925 |
| effb3+effb4 w:0.31/0.69 | 0.305165, 0.694835 | 0.730051 | 0.753543 | 0.706559 | 0.655642 | 0.588522 | 0.946971 |
| effb3+effb4 w:0.38/0.62 | 0.376079, 0.623921 | 0.731691 | 0.754132 | 0.709250 | 0.656398 | 0.592281 | 0.947622 |
| effb3+effb4 w:0.57/0.43 | 0.574764, 0.425236 | 0.729023 | 0.752397 | 0.705649 | 0.653955 | 0.587173 | 0.947362 |
| effb3+effb4 w:0.70/0.30 | 0.701408, 0.298592 | 0.724330 | 0.748237 | 0.700422 | 0.648183 | 0.579876 | 0.946189 |
| effb3+effb4 w:0.58/0.42 | 0.581942, 0.418058 | 0.729004 | 0.752373 | 0.705635 | 0.653866 | 0.587098 | 0.947752 |

## Appendix D — Guardrails for future project summaries

1. Start with the task and the final submission recipe. “SegFormer” refers to the backbone and the deployed competition decoder is U-Net.
2. For a formal score/rank quote **Version 7, 0.73275, 83/1,429** as verified in the report. For the local notebook's progression, quote **0.73288** and name its source. The small numerical difference remains unresolved.
3. Separate the train-only monitor score, tuned validation score, cross-fit calibration estimate, all-data monitored fit, and Kaggle hidden-set score. Compare like with like.
4. Distinguish a selected checkpoint epoch, a final completed training epoch and a partial checkpoint with the same basename. State the actual evidence if a checkpoint hash or identity is missing.
5. Recognize all five architectures and both types of finished training. The final test predictor uses B4/MiT-B3. R34 and B3 are still important experiments and B3 contributed to earlier blends.
6. When describing results from failed runs, label state and observed rows. Use completed runs for the headline architecture comparison. Treat equivalent histories as one result per architecture.
7. Describe TTA as averaging aligned probabilities. Describe probability rounding, mixed precision and class gates with their separate roles. Report the intended RLE geometry and distinguish total-mask filtering from connected-component filtering.
8. Keep all-data metrics and overlays labeled as reused-data fits. Use the 60-image diagnostic to illustrate failure modes with sample size and method. Use the external score for the competition outcome.
9. Treat original weights, private W&B access, local modules, a live deployment, and exact full reproduction as separate dependencies. Their absence does not prevent a useful audit or project explanation with this handoff.

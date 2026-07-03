# Lightweight Student–Teacher Anomaly Detection on MVTec AD 2

AIT304 (Advanced Issues of AI — Computer Vision) individual final project.

Unsupervised industrial anomaly detection with STFPM-style student–teacher
feature distillation. The contribution axis is **efficiency**: we show that a
compact dense ResNet student (`resnet10t`, 1.34M params) matches a ResNet-18
student (2.78M) under a unified training recipe, while a depthwise-separable
MobileNetV3 student is clearly worse — backbone *shape*, not just size,
determines distillation quality.

## Layout
```
configs/v2.yaml          # the single source of truth for the unified recipe
src/                     # library code
  common.py              # env + seeding (deterministic cuDNN)
  dataset.py             # MVTec AD 2 loader (per-lighting parsing)
  models.py              # frozen ResNet-18 teacher; students; CBAM
  core.py                # distillation loss; anomaly-map fusion (mean|prod)
  metrics.py             # AUROC/AP/F1, region AU-PRO@0.05 (SPR-derived)
  postprocess.py         # train-only thresholds; SuperADD-style morphology
  efficiency.py          # params/GMACs/latency/size (SPR methodology)
  engine.py              # unified train/eval (one path for every model)
scripts/
  preresize.py           # one-time 512px disk cache (bit-identical tensors)
  run.py                 # CLI for any single sweep
  recipe_search.py       # Phase 2: recipe selection on 2 dev categories
  run_full.py            # Phase 3: headline / seeds / optloss / cbam stages
  run_epochs.py          # training-length x capacity interaction ablation
  make_submission.py     # leaderboard package (float16 tiff + png -> tar.gz)
  measure_all.py         # efficiency table (GPU+CPU, student & full pipeline)
  make_figures.py        # all report figures
  make_summary.py        # markdown tables + v1-vs-v2 comparison
results/                 # CSVs + figures (v2_results.csv is the main table)
_v1_backup/              # the superseded first-iteration experiments
```

## Setup
```bash
conda create -n ait304 python=3.10
conda activate ait304
pip install -r requirements.txt   # torch (CUDA), timm, thop, scikit-image, ...
```
Dataset: [MVTec AD 2](https://www.mvtec.com/company/research/datasets/mvtec-ad-2)
(CC BY-NC-SA 4.0, research use only) unpacked at `mvtec_ad_2/mvtec_ad_2/`.

## Reproduce
```bash
python scripts/preresize.py                       # one-time 512px cache
python scripts/recipe_search.py                   # recipe selection (2 cats)
python scripts/run_full.py --stage headline seeds optloss cbam
python scripts/measure_all.py
python scripts/make_figures.py && python scripts/make_summary.py
```
Runs are seeded (deterministic cuDNN); every CSV row records its full config.

## Attribution
- Metrics (`cal_pro_score`) adapted from the VAND 4.0 **SPR** repository
  (`utils/metrics.py`); efficiency methodology from SPR `speed_metrics.py`.
- Morphological post-processing adapted from **SuperADD** `post_process.py`.
- μ+kσ train-statistic thresholding follows **ISVL++**.
- Backbones via **timm**; FLOPs via **thop**; STFPM conventions cross-checked
  against **anomalib**.
- MVTec AD 2 dataset © MVTec Software GmbH, CC BY-NC-SA 4.0.

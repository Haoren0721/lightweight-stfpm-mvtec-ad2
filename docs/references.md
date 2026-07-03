# Report reference list (all real, verified)

Working list for the v2 report (≥8 required). Verified against the local
papers in benchmark/ and the literature review done in June 2026.

1. **STFPM** — G. Wang, S. Han, E. Ding, D. Huang, "Student-Teacher Feature
   Pyramid Matching for Anomaly Detection," BMVC 2021. (arXiv:2103.04257)
   [our base architecture; product fusion of per-layer maps]
2. **MVTec AD 2** — L. Heckler-Kram, J.-H. Neudeck, U. Scheler, R. König,
   C. Steger, "The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised
   Anomaly Detection," arXiv:2503.21622, 2025. [dataset + SegF1/AU-PRO@0.05
   protocol + baseline numbers (PatchCore 3.7, EfficientAD 15.4, MSFlow 21.8,
   RD 18.1 SegF1 private)]
3. **MVTec AD (original)** — P. Bergmann, M. Fauser, D. Sattlegger, C. Steger,
   "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly
   Detection," CVPR 2019. [benchmark lineage]
4. **PatchCore** — K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox,
   P. Gehler, "Towards Total Recall in Industrial Anomaly Detection," CVPR
   2022. [memory-bank family, cited comparison]
5. **EfficientAD** — K. Batzner, L. Heckler, R. König, "EfficientAD: Accurate
   Visual Anomaly Detection at Millisecond-Level Latencies," WACV 2024.
   [efficient S-T reference point; its AD2 collapse motivates us]
6. **Reverse Distillation** — H. Deng, X. Li, "Anomaly Detection via Reverse
   Distillation from One-Class Embedding," CVPR 2022. [distillation family]
7. **CBAM** — S. Woo, J. Park, J.-Y. Lee, I. S. Kweon, "CBAM: Convolutional
   Block Attention Module," ECCV 2018. [attention ablation]
8. **ResNet** — K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for
   Image Recognition," CVPR 2016. [backbones]
9. **MobileNetV3** — A. Howard et al., "Searching for MobileNetV3," ICCV 2019.
   [lightweight student]
10. **ISVL++** — (VAND 4.0 tech report, local: benchmark/ISVL++/) "ISVL++:
    Towards a Unified Framework for Accurate Anomaly Localization in
    Challenging Industrial Settings." [μ+kσ thresholding, lighting aug,
    anomaly-map fusion reference]
11. **SuperADD** — (VAND 4.0 tech report, local: benchmark/SuperADD/)
    "SuperADD: Training-free Class-agnostic Anomaly Segmentation," CVPR 2026
    workshop. [morphological post-processing, train-only thresholds,
    'lightweight edge deployment' future-work endorsement]
12. **timm** — R. Wightman, "PyTorch Image Models," GitHub
    https://github.com/huggingface/pytorch-image-models, 2019. [backbone impl]
13. **anomalib** — S. Akcay et al., "Anomalib: A Deep Learning Library for
    Anomaly Detection," ICIP 2022. [STFPM reference implementation conventions]
14. **Uninformed Students** — P. Bergmann, M. Fauser, D. Sattlegger, C. Steger,
    "Uninformed Students: Student-Teacher Anomaly Detection With Discriminative
    Latent Embeddings," CVPR 2020. [S-T paradigm origin]

Notes for the report:
- resnet10t: cite timm (it is a timm architecture, tiered stem).
- Cited AD2 baseline SegF1 numbers are on test_private (leaderboard); our
  numbers are on test_public — every cross-reference must carry this caveat.
- thop for FLOPs counting: cite GitHub (Lyken17/pytorch-OpCounter).

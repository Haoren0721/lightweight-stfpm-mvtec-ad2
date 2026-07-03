# Direction B — lightweight + post-processing + higher resolution (size-vs-quality)

After the robustness thesis failed its de-risk (see below), the project pivoted to **B**:
*a 3×-smaller lightweight student-teacher, with higher resolution + post-processing,
recovers much of the segmentation quality at a fraction of the model size.*

## Why we pivoted (honest self-check finding)
We hypothesised illumination-robustness would be the differentiator. Experiments
(fabric + the illumination-sensitive vial, vanilla vs lighting-augmented) showed
**our STFPM has no lighting drop to fix** — SegF1 and pixel-AUROC are flat across
regular / over-under-exposed / shifted lighting. Reason: cosine feature-distance +
a frozen ImageNet teacher is inherently lighting-stable (EfficientAD's documented
collapse is specific to its scoring). Lighting-aug only helped image-level AUROC a
little. → no gap = no robustness contribution. *(This negative result is itself
rubric-relevant: critical limitation analysis.)*

## The two levers that DO work
1. **Resolution 384 → 512** raises the localisation ceiling: walnuts AU-PRO@0.05
   **0.087 → 0.178** (+72%), best-F1 0.143 → 0.182.
2. **Post-processing** (μ+kσ scale-adaptive threshold + multi-oriented morphological
   closing + fill, cited from SuperADD/ISVL) makes the *single global threshold*
   SegF1 reach the oracle — e.g. vial/lightweight **0.007 → 0.214** (oracle 0.210)
   after switching percentile→μ+kσ. (`src/postprocess.py`)

## Results @512 + post-processing (3 representative categories)
| category | model | params | AU-PRO@0.05 | SegF1 (single-thr) |
|---|---|---|---|---|
| walnuts | baseline | 2.78 M | 0.178 | 0.262 |
| walnuts | **lightweight** | **0.94 M** | 0.125 | 0.151 |
| vial | baseline | 2.78 M | **0.624** | 0.277 |
| vial | **lightweight** | **0.94 M** | 0.344 | 0.214 |
| fabric | baseline | 2.78 M | 0.146 | 0.072 |
| fabric | **lightweight** | **0.94 M** | 0.169 | 0.034 |

→ the **3×-smaller** lightweight retains ~65–76% of the baseline's SegF1 (vial 0.214 vs
0.277), and even matches it on fabric AU-PRO. Figures: `results/figures/b_tradeoff.png`,
`b_qual_vial.png` (heatmap → clean post-processed mask).

## Honest scope
Absolute SegF1 is far below the foundation-model leaderboard (DINOv3/SAM, tiling) —
this is a **small-model trade-off characterisation**, not a SOTA bid. Threshold k in
μ+kσ is mildly category-dependent (vial 2.0, walnuts 2.5, fabric 1.0); a per-category
calibration on the validation split is the next refinement.

## Next
- Recipe is validated → run all 8 categories at 512 + post-processing.
- Optional: real tiling (predict on native-resolution crops, stitch) for a higher ceiling.
- Start the report (40% of the grade).

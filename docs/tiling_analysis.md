# Resize vs native tiling — per-category analysis

Question: does native-resolution tiling (predict on 512 native crops, stitch) beat
square-resize-to-512 for our STFPM? Tested on 4 categories (baseline student).

| category (type) | metric | resize-512 | tiling | winner |
|---|---|---|---|---|
| walnuts (object, larger defects) | SegF1 | **0.234** | 0.123 | resize (tiling −47%) |
| | px-AUROC | **0.939** | 0.860 | resize |
| sheet_metal (thin scratches, 4:1 aspect) | SegF1 | 0.038 | **0.086** | **tiling (+126%)** |
| | px-AUROC | **0.799** | 0.762 | resize |
| can (sub-visible defects) | SegF1 | 0.0003 | 0.0003 | tie (~0 either way) |
| | px-AUROC | **0.847** | 0.815 | resize |
| fabric (texture) | SegF1 | **0.044** | 0.028 | resize |
| | px-AUROC | **0.749** | 0.668 | resize |

## Conclusion
**Tiling is NOT a general improvement — it helps exactly one category (sheet_metal).**
- It **helps** the extreme-aspect-ratio, thin-defect case (sheet_metal SegF1 +126%): square-resizing 4224×1056→512² destroys thin scratches; native tiles preserve them.
- It **hurts** object categories (walnuts −47%): 512 tiles lose the global context the model needs to judge a whole object.
- For can/fabric it does not help (resize is better or tied).
- Note: the tiling comparison here uses SegF1 and pixel-AUROC (both correct). (An earlier draft
  reported tiled AU-PRO as 0; that was a metric-call bug — `expect_fpr` passed positionally as
  `max_step` — now fixed. The SegF1/pixel-AUROC conclusions above are unaffected.)

## Recommendation (best-of, category-adaptive)
- **sheet_metal → tiling**; **all other 7 categories → resize-512** (the default pipeline).
- Net effect on the 8-category mean is small (one category improves). So we keep
  **resize-512 as the main pipeline** and report tiling as an *analyzed lever*: it
  trades global context for local detail, beneficial only when defects are tiny
  relative to a high-aspect image. This is a reportable insight, not a free win.

Figure: `results/figures/resize_vs_tiling.png`.

"""Accuracy metrics (adapted & cited from SPR utils/metrics.py, verified in v1).

- image-level AUROC / AP
- pixel-level AUROC / AP / best-F1 (single-global-threshold oracle upper bound)
- AU-PRO @ FPR<=0.05 (the MVTec AD 2 metric) and @0.3 (classic), region-based.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
from skimage import measure


def cal_pro_score(masks, amaps, max_step: int = 100, expect_fpr: float = 0.05) -> float:
    """Region-based AU-PRO up to expect_fpr (per SPR/MVTec definition).

    NOTE: always pass expect_fpr by KEYWORD — the v1 bug was 0.05 landing in
    max_step positionally, silently zeroing AU-PRO.
    """
    masks = [m.astype(np.uint8) for m in masks]
    amaps = [a.astype(np.float32) for a in amaps]
    if not masks or sum(int(m.sum()) for m in masks) == 0:
        return float("nan")
    min_v = min(a.min() for a in amaps)
    max_v = max(a.max() for a in amaps)
    if min_v == max_v:
        return 0.0
    delta = (max_v - min_v) / max_step
    regions = [measure.regionprops(measure.label(m)) for m in masks]
    inv = [1 - m for m in masks]
    total_inv = sum(int(i.sum()) for i in inv)
    pros, fprs = [], []
    for th in np.arange(min_v, max_v, delta):
        pro, fp = [], 0
        for m, a, regs, iv in zip(masks, amaps, regions, inv):
            binary = a > th
            for r in regs:
                c = r.coords
                pro.append(binary[c[:, 0], c[:, 1]].sum() / r.area)
            fp += int(np.logical_and(iv, binary).sum())
        pros.append(np.mean(pro) if pro else 0.0)
        fprs.append(fp / total_inv if total_inv else 0.0)
    pros, fprs = np.array(pros), np.array(fprs)
    idx = fprs <= expect_fpr
    if idx.sum() < 2:
        return 0.0
    fp_v, pr_v = fprs[idx], pros[idx]
    rng = fp_v.max() - fp_v.min()
    if rng <= 0:
        return 0.0
    return float(auc((fp_v - fp_v.min()) / rng, pr_v))


def best_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Best F1 over all thresholds (PR curve) — oracle upper bound for SegF1."""
    if y_true.sum() == 0:
        return 0.0
    p, r, _ = precision_recall_curve(y_true, y_score)
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(np.max(f1))


def compute_all(gt_sp, pr_sp, masks, amaps, with_pro: bool = True) -> dict:
    """gt_sp/pr_sp: 1D image labels/scores. masks/amaps: lists of 2D arrays."""
    gt_sp = np.asarray(gt_sp).astype(np.uint8)
    pr_sp = np.asarray(pr_sp).astype(np.float32)
    gt_px = np.concatenate([m.ravel() for m in masks]).astype(np.uint8)
    pr_px = np.concatenate([a.ravel() for a in amaps]).astype(np.float32)
    out = {
        "img_auroc": float(roc_auc_score(gt_sp, pr_sp)) if gt_sp.min() != gt_sp.max() else float("nan"),
        "img_ap": float(average_precision_score(gt_sp, pr_sp)) if gt_sp.max() > 0 else float("nan"),
        "px_auroc": float(roc_auc_score(gt_px, pr_px)) if gt_px.max() > 0 else float("nan"),
        "px_ap": float(average_precision_score(gt_px, pr_px)) if gt_px.max() > 0 else float("nan"),
        "px_f1_oracle": best_f1(gt_px, pr_px),
    }
    if with_pro:
        bad = [(m, a) for m, a in zip(masks, amaps) if m.sum() > 0]
        if bad:
            bm, ba = [m for m, _ in bad], [a for _, a in bad]
            # only the MVTec AD 2 variant (@0.05); @0.3 doubles cost, unused
            out["aupro_005"] = cal_pro_score(bm, ba, expect_fpr=0.05)
    return out

"""Thresholding + binary-mask post-processing (v2).

Thresholds are derived from NORMAL data only (train/validation splits) —
never from the labelled test set (the v1 headline run tuned k on test; fixed).

Two train-only policies, both reported:
  - musigma:  T = mu + k*sigma of train anomaly scores (ISVL++ style), fixed k.
  - valquant: T = q-th percentile of *validation-good* pixel scores — has a
    direct FPR interpretation (q=99.9 ~ 0.1% pixel FPR on unseen normals).

Morphology adapted & cited from SuperADD post_process.py:
threshold -> multi-oriented line closing -> fill holes.
"""
from __future__ import annotations

import cv2
import numpy as np


def musigma_threshold(train_scores: np.ndarray, k: float = 2.0) -> float:
    return float(train_scores.mean() + k * train_scores.std())


def valquant_threshold(val_scores: np.ndarray, q: float = 99.9) -> float:
    return float(np.percentile(val_scores, q))


def _line_kernel(radius: int, angle_deg: float) -> np.ndarray:
    size = 2 * radius + 1
    k = np.zeros((size, size), np.uint8)
    c = size // 2
    rad = np.deg2rad(angle_deg)
    dx, dy = radius * np.cos(rad), radius * np.sin(rad)
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))),
             (int(round(c + dx)), int(round(c + dy))), 1, 2)
    return k


def multi_oriented_closing(amap: np.ndarray, threshold: float, radius: int = 12,
                           n_angles: int = 8, lower_factor: float = 0.8) -> np.ndarray:
    binary = np.where(amap > threshold, 255, 0).astype(np.uint8)
    pad = radius + 1
    padded = np.pad(binary, pad, mode="constant")
    out = padded.copy()
    for i in range(n_angles):
        k = _line_kernel(radius, 180.0 * i / n_angles)
        out = np.maximum(out, cv2.morphologyEx(padded, cv2.MORPH_CLOSE, k))
    out = out[pad:-pad, pad:-pad]
    if lower_factor is not None:
        out = np.where(amap > threshold * lower_factor, out, 0)
    return out


def fill_holes(binary: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled


def postprocess(amap: np.ndarray, threshold: float, radius: int = 12) -> np.ndarray:
    """Continuous anomaly map -> clean binary mask in {0,1}."""
    m = multi_oriented_closing(amap, threshold, radius=radius)
    m = fill_holes(m)
    return (m > 0).astype(np.uint8)

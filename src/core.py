"""Distillation loss + anomaly map computation (v2).

Loss on L2-normalised features (channel dim), as in STFPM:
  - 'mse'    : mean over layers of MSE(normalize(s), normalize(t))
  - 'cosine' : mean over layers of (1 - cos(s, t))

Anomaly map: per-layer (1 - cos), bilinear-upsampled to image size, then fused
across layers by 'mean' (ISVL++ cal_anomaly_maps) or 'prod' (STFPM original,
element-wise product — emphasises pixels anomalous at every scale).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _l2n(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, p=2, dim=1)


def distillation_loss(student_feats, teacher_feats, loss_type: str = "mse") -> torch.Tensor:
    total = 0.0
    for s, t in zip(student_feats, teacher_feats):
        if loss_type == "mse":
            total = total + F.mse_loss(_l2n(s), _l2n(t))
        elif loss_type == "cosine":
            total = total + (1.0 - F.cosine_similarity(s, t, dim=1)).mean()
        else:
            raise ValueError(f"unknown loss_type: {loss_type}")
    return total / len(student_feats)


@torch.no_grad()
def anomaly_map(student_feats, teacher_feats, out_size: int,
                fusion: str = "mean") -> torch.Tensor:
    """(B, out_size, out_size) anomaly map; higher = more anomalous."""
    maps = []
    for s, t in zip(student_feats, teacher_feats):
        d = 1.0 - F.cosine_similarity(s.float(), t.float(), dim=1)  # (B, H, W)
        d = F.interpolate(d.unsqueeze(1), size=(out_size, out_size),
                          mode="bilinear", align_corners=False)
        maps.append(d)
    stack = torch.cat(maps, dim=1)  # (B, L, S, S)
    if fusion == "mean":
        return stack.mean(dim=1)
    if fusion == "prod":
        return stack.clamp_min(1e-8).prod(dim=1)
    raise ValueError(f"unknown fusion: {fusion}")


def image_score(amap: np.ndarray, top_frac: float = 0.01) -> float:
    """Image-level score = mean of the top-`top_frac` pixels of the map."""
    flat = np.sort(amap.ravel())
    k = max(1, int(top_frac * flat.size))
    return float(flat[-k:].mean())

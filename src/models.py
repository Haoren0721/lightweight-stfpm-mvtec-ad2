"""Teacher + student models for STFPM-style feature distillation (v2).

Teacher: frozen ImageNet-pretrained ResNet18, multi-scale features at strides
4/8/16 (channels 64/128/256).

Students (selectable via config, all trained from scratch):
  - resnet18            : same-capacity baseline (STFPM original setting)
  - resnet10t           : compact dense ResNet (~half the params) — v1 headline
  - mobilenetv3_small_100: depthwise-separable student (negative result in v1)
Any student whose per-scale channels differ from the teacher gets 1x1
projections; optional per-scale CBAM attention before the projection.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

TEACHER_BACKBONE = "resnet18"
TEACHER_OUT_INDICES = (1, 2, 3)  # strides 4, 8, 16
TEACHER_CHANNELS = (64, 128, 256)


class Teacher(nn.Module):
    def __init__(self, backbone: str = TEACHER_BACKBONE):
        super().__init__()
        self.backbone = timm.create_model(
            backbone, pretrained=True, features_only=True,
            out_indices=TEACHER_OUT_INDICES,
        )
        self.channels = self.backbone.feature_info.channels()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):  # keep frozen/eval regardless
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self.backbone(x)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x):
        avg = self.mlp(x.mean((2, 3), keepdim=True))
        mx = self.mlp(x.amax((2, 3), keepdim=True))
        return torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return torch.sigmoid(self.conv(s))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018)."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        return x * self.sa(x)


class Student(nn.Module):
    """From-scratch student aligned (channels + scales) with the teacher."""

    def __init__(self, backbone: str = "resnet18", use_cbam: bool = False):
        super().__init__()
        self.backbone_name = backbone
        self.backbone = timm.create_model(
            backbone, pretrained=False, features_only=True,
            out_indices=TEACHER_OUT_INDICES,
        )
        src = self.backbone.feature_info.channels()
        self.use_cbam = use_cbam
        self.att = nn.ModuleList(
            [CBAM(c) if use_cbam else nn.Identity() for c in src])
        # identity when channels already match (e.g. resnet18/resnet10t)
        self.proj = nn.ModuleList(
            [nn.Identity() if c == t else nn.Conv2d(c, t, 1, bias=False)
             for c, t in zip(src, TEACHER_CHANNELS)])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = self.backbone(x)
        return [pr(att(f)) for f, att, pr in zip(feats, self.att, self.proj)]


def build_student(backbone: str, use_cbam: bool = False) -> Student:
    return Student(backbone=backbone, use_cbam=use_cbam)


def count_params(model: nn.Module) -> float:
    """Trainable parameters in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

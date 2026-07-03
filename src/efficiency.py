"""Efficiency measurement (methodology adapted & cited from SPR speed_metrics.py).

Measures a module (student-only, or the full teacher+student pipeline) at a
fixed input resolution: params (M), GMACs (thop), latency (ms, CUDA events on
GPU / perf_counter on CPU, with warmup), FPS, serialized size (MB).
"""
from __future__ import annotations

import io
import time

import torch

from common import set_seed  # noqa: F401  (env setup)


@torch.no_grad()
def measure(model: torch.nn.Module, image_size: int = 512, device: str = "cuda",
            warmup: int = 20, iters: int = 100, batch_size: int = 1) -> dict:
    model = model.to(device).eval()
    x = torch.randn(batch_size, 3, image_size, image_size, device=device)

    from thop import profile
    macs, _ = profile(model, inputs=(x,), verbose=False)
    gmacs = macs / 1e9 / batch_size

    for _ in range(warmup):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            model(x)
        end.record()
        torch.cuda.synchronize()
        total_ms = start.elapsed_time(end)
    else:
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        total_ms = (time.perf_counter() - t0) * 1000.0

    latency = total_ms / iters / batch_size
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return dict(
        params_M=sum(p.numel() for p in model.parameters()) / 1e6,
        gmacs=gmacs,
        latency_ms=latency,
        fps=1000.0 / latency,
        size_MB=buf.getbuffer().nbytes / 1e6,
        device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        image_size=image_size,
        batch_size=batch_size,
    )


class FullPipeline(torch.nn.Module):
    """Teacher + student + anomaly-map fusion — what actually runs at inference."""

    def __init__(self, teacher, student, out_size: int, fusion: str = "mean"):
        super().__init__()
        self.teacher, self.student = teacher, student
        self.out_size, self.fusion = out_size, fusion

    def forward(self, x):
        from core import anomaly_map
        return anomaly_map(self.student(x), self.teacher(x), self.out_size, self.fusion)

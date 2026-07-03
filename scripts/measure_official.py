"""Runtime + memory per the OFFICIAL MVTec AD 2 protocol
(measure_runtime_and_memory.py): batch 1, includes host->device transfer and
device->host result copy; 1000 warmup + 1000 timed iterations; memory =
reserved_bytes.all.peak in MiB. Values go into the submission form.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import set_seed  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from core import anomaly_map  # noqa: E402
from models import Teacher, build_student  # noqa: E402

WARMUP, ITERS, SIZE = 1000, 1000, 512


def main() -> None:
    set_seed(42)
    torch.set_grad_enabled(False)
    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    teacher = Teacher().to(dev).eval()
    student = build_student("resnet18").to(dev).eval()

    times = []
    for i in range(WARMUP + ITERS):
        x = torch.as_tensor(np.random.randn(1, 3, SIZE, SIZE), dtype=torch.float32)
        t0 = time.time()
        xd = x.to(dev)
        am = anomaly_map(student(xd), teacher(xd), SIZE, "mean").cpu()
        times.append(time.time() - t0)
    times = times[WARMUP:]
    peak = torch.cuda.memory_stats()["reserved_bytes.all.peak"] / (1024 ** 2)
    print(f"runtime mean {np.mean(times)*1000:.1f} ms  std {np.std(times)*1000:.1f}  "
          f"min {np.min(times)*1000:.1f}  max {np.max(times)*1000:.1f}")
    print(f"peak reserved memory {peak:.0f} MiB")


if __name__ == "__main__":
    main()

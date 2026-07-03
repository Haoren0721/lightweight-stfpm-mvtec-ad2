"""Efficiency table (v2): student-only AND full pipeline (teacher+student+map),
GPU and CPU, for all three students + teacher reference.
Writes results/v2_efficiency.csv. Honest reporting: the full pipeline is what
runs in deployment; student-only shows the compression achieved.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import set_seed  # noqa: E402
from efficiency import FullPipeline, measure  # noqa: E402
from models import Teacher, build_student  # noqa: E402

OUT = ROOT / "results" / "v2_efficiency.csv"
SIZE = 512
STUDENTS = ["resnet18", "resnet10t", "mobilenetv3_small_100"]


def main() -> None:
    set_seed(42)
    rows = []

    def add(name, model, device, **kw):
        e = measure(model, image_size=SIZE, device=device,
                    warmup=(20 if device == "cuda" else 3),
                    iters=(100 if device == "cuda" else 15))
        rows.append(dict(model=name, scope=kw.get("scope", "student"),
                         device_kind=device, **{k: round(v, 4) if isinstance(v, float) else v
                                                for k, v in e.items()}))
        print(f"  {name:28s} {kw.get('scope','student'):9s} {device:4s} "
              f"params={e['params_M']:.3f}M gmacs={e['gmacs']:.2f} "
              f"lat={e['latency_ms']:.2f}ms size={e['size_MB']:.2f}MB", flush=True)

    teacher = Teacher()
    add("teacher_resnet18", teacher, "cuda", scope="teacher")
    for s in STUDENTS:
        st = build_student(s)
        add(s, st, "cuda", scope="student")
        add(s, FullPipeline(Teacher(), build_student(s), SIZE, "mean"), "cuda",
            scope="pipeline")
    for s in STUDENTS:
        add(s, build_student(s), "cpu", scope="student")
        add(s, FullPipeline(Teacher(), build_student(s), SIZE, "mean"), "cpu",
            scope="pipeline")

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()

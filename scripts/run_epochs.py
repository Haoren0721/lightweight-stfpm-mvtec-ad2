"""Epochs x student-capacity interaction ablation (explains the v1->v2 flip).

v1 trained resnet10t for 10 epochs and found it MATCHING resnet18; the unified
50-epoch v2 recipe finds it clearly behind on AU-PRO. Hypothesis: longer
mimicry training widens the capacity gap (the big student keeps improving its
teacher fit, the small one saturates). Test: {10, 25} epochs for resnet18 and
resnet10t on vial + walnuts (adamw/mse/mean, seed 42); 50-epoch points come
from the headline runs. Writes results/v2_results_E.csv (tag=epochs).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import set_seed  # noqa: E402
import yaml  # noqa: E402

from engine import run_experiment  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run import append_row  # noqa: E402

OUT = ROOT / "results" / "v2_results_E.csv"


def main() -> None:
    base = yaml.safe_load((ROOT / "configs" / "v2.yaml").read_text(encoding="utf-8"))
    for ep in (10, 25):
        for student in ("resnet18", "resnet10t"):
            for cat in ("vial", "walnuts"):
                cfg = dict(base, student=student, epochs=ep)
                print(f"=== epochs {cat}/{student}/{ep}ep ===", flush=True)
                t0 = time.time()
                # separate dir: run_tag has no epochs field, must not overwrite
                # the headline 50-epoch checkpoints (deliverables)
                row = run_experiment(str(ROOT / cfg["data_root"]), cat, cfg,
                                     ckpt_dir=str(ROOT / "checkpoints" / "epochs_ablation"))
                row["tag"] = "epochs"
                append_row(OUT, row)
                print(f"  -> {ep}ep {cat}/{student} px={row['px_auroc']} "
                      f"aupro={row['aupro_005']} img={row['img_auroc']} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    print("EPOCHS ABLATION DONE.", flush=True)


if __name__ == "__main__":
    main()

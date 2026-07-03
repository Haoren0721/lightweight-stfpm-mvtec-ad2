"""Phase 2 recipe search (v2 vs v1 gaming): find the unified training recipe.

Grid (student = resnet18 baseline, on 2 dev categories fabric + walnuts):
  - optimizer/epochs: sgd50 (STFPM-style), adamw50, sgd25 (v1-length control)
  - fusion: mean vs prod — evaluated from the SAME checkpoint (eval-only knob)
v1 reference (adamw/mse/25ep/@512, mean): fabric px 0.7485 aupro 0.1216;
walnuts px 0.9352 aupro 0.1653.
Writes results/v2_recipe.csv (one row per (train combo, fusion)).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import set_seed  # noqa: E402  (env setup)
import yaml  # noqa: E402

from engine import evaluate_one, run_tag, train_one  # noqa: E402
from dataset import clear_cache  # noqa: E402
from models import build_student, count_params  # noqa: E402

OUT = ROOT / "results" / "v2_recipe.csv"
CATS = ["fabric", "walnuts"]
COMBOS = [  # (optimizer, loss, epochs)
    ("sgd", "mse", 50),
    ("adamw", "mse", 50),
    ("sgd", "mse", 25),
]


def main() -> None:
    base = yaml.safe_load((ROOT / "configs" / "v2.yaml").read_text(encoding="utf-8"))
    base["student"] = "resnet18"
    rows = []
    for cat in CATS:
        clear_cache()  # 16GB RAM: keep at most one category's tensors cached
        for opt, loss, ep in COMBOS:
            cfg = dict(base, optimizer=opt, loss=loss, epochs=ep)
            print(f"=== TRAIN {cat} {opt}/{loss}/{ep}ep ===", flush=True)
            ckpt, hist, tsec = train_one(str(ROOT / cfg["data_root"]), cat, cfg,
                                         ckpt_dir=str(ROOT / "checkpoints"))
            for fusion in ("mean", "prod"):
                ecfg = dict(cfg, fusion=fusion)
                print(f"--- eval fusion={fusion}", flush=True)
                r = evaluate_one(str(ROOT / cfg["data_root"]), cat, ckpt, ecfg)
                r.pop("by_light", None)
                row = dict(category=cat, optimizer=opt, loss=loss, epochs=ep,
                           fusion=fusion, train_time_s=round(tsec, 1),
                           **{k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in r.items()})
                rows.append(row)
                with open(OUT, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader(); w.writerows(rows)
                print(f"  -> px={row['px_auroc']} aupro={row['aupro_005']} "
                      f"img={row['img_auroc']} f1o={row['px_f1_oracle']} "
                      f"segf1_vq_pp={row['segf1_vq_pp']}", flush=True)
    print("RECIPE SEARCH DONE.", flush=True)


if __name__ == "__main__":
    main()

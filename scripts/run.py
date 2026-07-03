"""CLI driver: train+eval any (categories x config) sweep, append rows to a CSV.

Examples
--------
python scripts/run.py --cats fabric walnuts --student resnet18 --out results/v2.csv
python scripts/run.py --cats all --student resnet10t --seed 1 --tag full
Every hyperparameter defaults to configs/v2.yaml and can be overridden.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import set_seed  # noqa: E402  (env setup first)
import yaml  # noqa: E402

from dataset import CATEGORIES  # noqa: E402
from engine import run_experiment  # noqa: E402


def load_cfg(overrides: dict) -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "v2.yaml").read_text(encoding="utf-8"))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def append_row(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats", nargs="+", default=["fabric"],
                    help="category names or 'all'")
    ap.add_argument("--student", default=None)
    ap.add_argument("--use_cbam", action="store_true", default=None)
    ap.add_argument("--optimizer", default=None)
    ap.add_argument("--loss", default=None)
    ap.add_argument("--fusion", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--image_size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="results/v2_results.csv")
    ap.add_argument("--qual", action="store_true", help="save qualitative maps")
    ap.add_argument("--tag", default="", help="free-text run tag column")
    args = ap.parse_args()

    cats = CATEGORIES if args.cats == ["all"] else args.cats
    cfg = load_cfg({k: getattr(args, k) for k in
                    ("student", "use_cbam", "optimizer", "loss", "fusion",
                     "epochs", "batch_size", "image_size", "seed")})
    out = ROOT / args.out
    print(f"config: {json.dumps({k: v for k, v in cfg.items() if k != 'data_root'})}",
          flush=True)

    for cat in cats:
        print(f"=== {cat} / {cfg['student']} (seed {cfg['seed']}) ===", flush=True)
        row = run_experiment(str(ROOT / cfg["data_root"]), cat, cfg,
                             ckpt_dir=str(ROOT / "checkpoints"),
                             qual_dir=str(ROOT / "results" / "qual") if args.qual else None)
        row["tag"] = args.tag
        append_row(out, row)
        brief = {k: row[k] for k in
                 ("px_auroc", "aupro_005", "img_auroc", "segf1_mu_pp", "segf1_vq_pp",
                  "px_f1_oracle", "train_time_s")}
        print(f"  -> {brief}", flush=True)
    print("SWEEP DONE.", flush=True)


if __name__ == "__main__":
    main()

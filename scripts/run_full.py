"""Phase 3 driver: full experiment matrix with the unified v2 recipe.

Stages (run selectively via --stage, in priority order):
  headline : {resnet18, resnet10t, mobilenetv3_small_100} x 8 cats x seed 42
  seeds    : seeds {1, 2} for {resnet18, resnet10t} x 8 cats (variance)
  optloss  : optimizer x loss 2x2 completion (sgd/cosine, adamw/cosine)
             on fabric+walnuts, resnet18 (sgd/mse & adamw/mse come from Phase 2
             only if epochs match; rerun here for a self-contained matrix)
  cbam     : resnet10t + CBAM on fabric/walnuts/vial (attention ablation)
All rows -> results/v2_results.csv. Qualitative maps saved for headline seed 42.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import set_seed  # noqa: E402  (env setup)
import yaml  # noqa: E402

from dataset import CATEGORIES  # noqa: E402
from engine import run_experiment  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run import append_row  # noqa: E402

OUT = ROOT / "results" / "v2_results.csv"


def base_cfg() -> dict:
    return yaml.safe_load((ROOT / "configs" / "v2.yaml").read_text(encoding="utf-8"))


def already_done(cat: str, cfg: dict, tag: str) -> bool:
    """Resume support: skip runs whose row already landed in OUT."""
    if not OUT.exists():
        return False
    import csv as _csv
    with open(OUT, newline="", encoding="utf-8") as f:
        for r in _csv.DictReader(f):
            if (r["category"] == cat and r["student"] == cfg["student"]
                    and int(r["seed"]) == cfg["seed"] and r.get("tag") == tag
                    and int(r["cbam"]) == int(bool(cfg.get("use_cbam")))):
                return True
    return False


def do(cfg: dict, cat: str, tag: str, qual: bool = False) -> None:
    if already_done(cat, cfg, tag):
        print(f"  -> [{tag}] {cat}/{cfg['student']}/s{cfg['seed']} already in "
              f"{OUT.name}, skipped", flush=True)
        return
    t0 = time.time()
    row = run_experiment(str(ROOT / cfg["data_root"]), cat, cfg,
                         ckpt_dir=str(ROOT / "checkpoints"),
                         qual_dir=str(ROOT / "results" / "qual") if qual else None)
    row["tag"] = tag
    append_row(OUT, row)
    print(f"  -> [{tag}] {cat}/{cfg['student']}/s{cfg['seed']} "
          f"px={row['px_auroc']} aupro={row['aupro_005']} img={row['img_auroc']} "
          f"segf1_vq_pp={row['segf1_vq_pp']} ({time.time()-t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", required=True,
                    choices=["headline", "seeds", "optloss", "cbam"])
    ap.add_argument("--cats", nargs="+", default=None,
                    help="category subset (for parallel shards); default all 8")
    ap.add_argument("--out", default=None,
                    help="per-shard CSV (merge later); default results/v2_results.csv")
    args = ap.parse_args()
    cats = args.cats or CATEGORIES
    global OUT
    if args.out:
        OUT = ROOT / args.out

    if "headline" in args.stage:
        for student in ("resnet18", "resnet10t", "mobilenetv3_small_100"):
            for cat in cats:
                cfg = dict(base_cfg(), student=student)
                print(f"=== headline {cat}/{student} ===", flush=True)
                do(cfg, cat, "headline", qual=True)

    if "seeds" in args.stage:
        # all 3 students: the mnv3-vs-r10t AU-PRO ranking needs variance evidence
        for seed in (1, 2):
            for student in ("resnet18", "resnet10t", "mobilenetv3_small_100"):
                for cat in cats:
                    cfg = dict(base_cfg(), student=student, seed=seed)
                    print(f"=== seeds {cat}/{student}/s{seed} ===", flush=True)
                    do(cfg, cat, "seeds")

    if "optloss" in args.stage:
        for opt in ("sgd", "adamw"):
            for loss in ("mse", "cosine"):
                for cat in ("fabric", "walnuts"):
                    cfg = dict(base_cfg(), student="resnet18", optimizer=opt, loss=loss)
                    print(f"=== optloss {cat}/{opt}/{loss} ===", flush=True)
                    do(cfg, cat, "optloss")

    if "cbam" in args.stage:
        for cat in ("fabric", "walnuts", "vial"):
            cfg = dict(base_cfg(), student="resnet10t", use_cbam=True)
            print(f"=== cbam {cat}/resnet10t+cbam ===", flush=True)
            do(cfg, cat, "cbam")

    print("RUN_FULL DONE.", flush=True)


if __name__ == "__main__":
    main()

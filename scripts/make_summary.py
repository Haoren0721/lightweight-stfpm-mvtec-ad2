"""Phase 4: summary tables (markdown) + explicit v1-vs-v2 comparison.

Reads results/v2_results.csv (+ _v1_backup/results/*.csv for the gaming table)
and writes results/summary.md with report-ready tables.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import set_seed  # noqa: E402  (env setup)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dataset import CATEGORIES  # noqa: E402

RES = ROOT / "results"
V1 = ROOT / "_v1_backup" / "results"

# segf1_mu_pp (train mu+2sigma + morphology) is the headline SegF1 policy —
# better mean than the val-quantile policy; vq stays in the analysis figure.
METRICS = ["img_auroc", "px_auroc", "px_ap", "aupro_005", "segf1_mu_pp", "px_f1_oracle"]


def md(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: floatfmt.format(v) if pd.notna(v) else "-")
    return d.to_markdown(index=False)


def main() -> None:
    out = ["# v2 results summary\n"]
    p = RES / "v2_results.csv"
    if not p.exists():
        print("no v2_results.csv yet"); return
    df = pd.read_csv(p)
    h = df[df["tag"] == "headline"]

    # --- headline per-category table ---
    out.append("## Headline: unified recipe, per category (test_public)\n")
    for student in ("resnet18", "resnet10t", "mobilenetv3_small_100"):
        sub = h[h["student"] == student]
        if not len(sub):
            continue
        t = sub[["category"] + METRICS + ["params_M"]].sort_values("category")
        mean = t[METRICS].mean()
        mrow = {"category": "**mean**", "params_M": t["params_M"].iloc[0],
                **{m: mean[m] for m in METRICS}}
        t = pd.concat([t, pd.DataFrame([mrow])], ignore_index=True)
        out.append(f"### student = {student}\n\n" + md(t) + "\n")

    # --- seed variance ---
    s = df[df["tag"].isin(["headline", "seeds"])]
    if s["seed"].nunique() > 1:
        out.append("## Seed variance (mean over categories, per seed)\n")
        g = (s.groupby(["student", "seed"])[["px_auroc", "aupro_005", "segf1_vq_pp"]]
             .mean().reset_index())
        out.append(md(g) + "\n")
        gg = (g.groupby("student")[["px_auroc", "aupro_005", "segf1_vq_pp"]]
              .agg(["mean", "std"]))
        gg.columns = ["_".join(c) for c in gg.columns]
        out.append(md(gg.reset_index()) + "\n")

    # --- optimizer x loss ---
    m = df[df["tag"] == "optloss"]
    if len(m):
        out.append("## Optimizer x loss (ResNet-18 student, fabric+walnuts)\n")
        t = (m.groupby(["optimizer", "loss"])[["px_auroc", "aupro_005", "img_auroc"]]
             .mean().reset_index())
        out.append(md(t) + "\n")

    # --- CBAM ---
    c = df[df["tag"] == "cbam"]
    if len(c):
        out.append("## CBAM ablation (resnet10t, 3 cats)\n")
        base = h[(h["student"] == "resnet10t") &
                 (h["category"].isin(c["category"].unique()))]
        t = pd.concat([base.assign(variant="no CBAM"), c.assign(variant="+CBAM")])
        t = (t.groupby("variant")[["px_auroc", "aupro_005", "segf1_vq_pp", "params_M"]]
             .mean().reset_index())
        out.append(md(t) + "\n")

    # --- v1 vs v2 gaming table ---
    v1_map = {}
    f1 = V1 / "full_results.csv"
    if f1.exists():
        v1 = pd.read_csv(f1)
        for _, r in v1[v1["model"] == "baseline"].iterrows():
            v1_map[("resnet18", r["category"])] = r
        for _, r in v1[v1["model"] == "lightweight"].iterrows():
            v1_map[("mobilenetv3_small_100", r["category"])] = r
    f2 = V1 / "resnet10t_results.csv"
    if f2.exists():
        for _, r in pd.read_csv(f2).iterrows():
            if r["category"] != "mean":
                v1_map[("resnet10t", r["category"])] = r
    if v1_map and len(h):
        out.append("## v1 vs v2 (same student, per category)\n\n"
                   "v1: mixed recipes (10-25ep, adamw, bs4-8, k tuned on test); "
                   "v2: unified adamw/mse/50ep/bs8, train-only mu+2sigma threshold.\n")
        rows = []
        for (student, cat), r1 in sorted(v1_map.items()):
            r2 = h[(h["student"] == student) & (h["category"] == cat)]
            if not len(r2):
                continue
            r2 = r2.iloc[0]
            rows.append(dict(
                student=student, category=cat,
                px_v1=r1["px_auroc"], px_v2=r2["px_auroc"],
                dpx=r2["px_auroc"] - r1["px_auroc"],
                aupro_v1=r1["aupro_005"], aupro_v2=r2["aupro_005"],
                daupro=r2["aupro_005"] - r1["aupro_005"],
                segf1_v1=r1["segf1"], segf1_v2=r2["segf1_mu_pp"],
                dsegf1=r2["segf1_mu_pp"] - r1["segf1"]))
        if rows:
            t = pd.DataFrame(rows)
            agg = t.groupby("student")[["dpx", "daupro", "dsegf1"]].mean().reset_index()
            out.append(md(t) + "\n\n### mean improvement (v2 - v1)\n\n" + md(agg) + "\n")

    (RES / "summary.md").write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {RES / 'summary.md'}")


if __name__ == "__main__":
    main()

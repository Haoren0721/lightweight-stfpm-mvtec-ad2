"""Phase 4: generate all report figures from results/v2_*.csv (+ qual npz).

Robust to partially-completed sweeps: each figure is skipped (with a note)
if its data isn't there yet. Writes PNG (150 dpi) into results/figures/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import set_seed  # noqa: E402  (env setup)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dataset import CATEGORIES, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DPI = 150

STUDENT_LABEL = {
    "resnet18": "ResNet-18 (baseline)",
    "resnet10t": "ResNet-10t",
    "mobilenetv3_small_100": "MobileNetV3-S",
}
STUDENT_COLOR = {
    "resnet18": "#4878d0", "resnet10t": "#d65f5f", "mobilenetv3_small_100": "#6acc64",
}

# Cited SegF1 (%) on the PRIVATE leaderboard (test_private), from the MVTec AD 2
# paper / VAND 3.0 leaderboard — NOT directly comparable to our test_public
# numbers; used with an explicit caveat in the caption.
CITED = {  # name: (params_M_total, segf1_private_%)
    "PatchCore": (68.0, 3.7), "EfficientAD": (8.1, 15.4), "MSFlow": (91.0, 21.8),
    "SimpleNet": (72.8, 17.7), "RD": (80.6, 18.1), "DSR": (40.0, 10.9),
}


def headline(df: pd.DataFrame) -> pd.DataFrame:
    """Headline + seeds rows: every (student, category) has 3 seeds."""
    h = df[df["tag"].isin(["headline", "seeds"])]
    return h if len(h) else df


def fig_tradeoff(df: pd.DataFrame) -> None:
    h = headline(df)
    per_seed = h.groupby(["student", "seed"])[["px_auroc", "segf1_mu_pp"]].mean()
    means = h.groupby("student").agg(
        params=("params_M", "first"), px=("px_auroc", "mean"),
        seg=("segf1_mu_pp", "mean"), n=("category", "nunique")).reset_index()
    err = per_seed.groupby("student").std()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for _, r in means.iterrows():
        ax.errorbar(r["params"], r["px"], yerr=err.loc[r["student"], "px_auroc"],
                    fmt="o", ms=11, capsize=4,
                    color=STUDENT_COLOR[r["student"]], zorder=3,
                    label=f"{STUDENT_LABEL[r['student']]} ({r['params']:.2f}M)")
        ax.annotate(f"{r['px']:.3f}", (r["params"], r["px"]),
                    textcoords="offset points", xytext=(8, 6), fontsize=9)
    ax.set_xlabel("student parameters (M)"); ax.set_ylabel("mean pixel AUROC (8 cats)")
    ax.set_title("(a) accuracy vs size — ours (test_public)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    for _, r in means.iterrows():
        ax.scatter(r["params"], 100 * r["seg"], s=140, zorder=3,
                   color=STUDENT_COLOR[r["student"]])
        ax.annotate(STUDENT_LABEL[r["student"]].split(" (")[0],
                    (r["params"], 100 * r["seg"]),
                    textcoords="offset points", xytext=(7, 5), fontsize=8)
    for name, (p, s) in CITED.items():
        ax.scatter(p, s, s=90, facecolors="none", edgecolors="gray", zorder=2)
        ax.annotate(name, (p, s), textcoords="offset points", xytext=(6, 4),
                    fontsize=8, color="gray")
    ax.set_xscale("log")
    ax.set_xlabel("total parameters (M, log)"); ax.set_ylabel("SegF1 (%)")
    ax.set_title("(b) SegF1 vs size — cited methods: private set (hollow)")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(FIG / "tradeoff_scatter.png", dpi=DPI)
    plt.close(fig); print("wrote tradeoff_scatter.png")


def fig_per_category(df: pd.DataFrame) -> None:
    h = headline(df)
    students = [s for s in STUDENT_LABEL if s in set(h["student"])]
    x = np.arange(len(CATEGORIES)); w = 0.8 / max(len(students), 1)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for ax, metric, name in ((axes[0], "px_auroc", "pixel AUROC"),
                             (axes[1], "aupro_005", "AU-PRO@0.05")):
        for i, s in enumerate(students):
            g = h[h["student"] == s].groupby("category")[metric]
            mean, std = g.mean(), g.std()
            vals = [mean.get(c, np.nan) for c in CATEGORIES]
            errs = [std.get(c, 0.0) for c in CATEGORIES]
            ax.bar(x + i * w, vals, w, yerr=errs, capsize=2,
                   color=STUDENT_COLOR[s], label=STUDENT_LABEL[s])
        ax.set_ylabel(name); ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8); axes[1].set_xticks(x + w)
    axes[1].set_xticklabels(CATEGORIES, rotation=20)
    fig.suptitle("Per-category accuracy, unified recipe, 3 seeds (test_public)")
    fig.tight_layout(); fig.savefig(FIG / "per_category_bars.png", dpi=DPI)
    plt.close(fig); print("wrote per_category_bars.png")


def fig_qualitative() -> None:
    quals = sorted((RES / "qual").glob("*_qual.npz"))
    pick = [q for q in quals if q.name.startswith(("walnuts", "vial", "fruit_jelly"))
            and "_resnet10t_" in q.name][:3]
    if not pick:
        print("qualitative: no npz yet, skipped"); return
    mean = np.array(IMAGENET_MEAN)[:, None, None]
    std = np.array(IMAGENET_STD)[:, None, None]
    fig, axes = plt.subplots(len(pick), 3, figsize=(8.5, 2.9 * len(pick)))
    axes = np.atleast_2d(axes)
    for r, q in enumerate(pick):
        z = np.load(q)
        img = np.clip(z["imgs"][0] * std + mean, 0, 1).transpose(1, 2, 0)
        axes[r, 0].imshow(img); axes[r, 0].set_ylabel(q.name.split("_")[0], fontsize=10)
        axes[r, 1].imshow(z["masks"][0], cmap="gray")
        axes[r, 2].imshow(img); axes[r, 2].imshow(z["amaps"][0], cmap="jet", alpha=0.45)
        for c, t in enumerate(("input", "ground truth", "anomaly map (ours)")):
            axes[r, c].set_title(t if r == 0 else "", fontsize=10)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    fig.tight_layout(); fig.savefig(FIG / "qualitative.png", dpi=DPI)
    plt.close(fig); print("wrote qualitative.png")


def fig_loss_curves() -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    found = False
    for s in STUDENT_LABEL:
        for ck in sorted((ROOT / "checkpoints").glob(f"walnuts_{s}_adamw_mse_s42.pth")):
            hist = torch.load(ck, map_location="cpu").get("loss_history")
            if hist:
                ax.plot(range(1, len(hist) + 1), hist, color=STUDENT_COLOR[s],
                        label=STUDENT_LABEL[s]); found = True
            break
    if not found:
        print("loss curves: no checkpoints yet, skipped"); plt.close(fig); return
    ax.set_xlabel("epoch"); ax.set_ylabel("distillation loss (walnuts)")
    ax.set_yscale("log"); ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "loss_curves.png", dpi=DPI)
    plt.close(fig); print("wrote loss_curves.png")


def fig_optloss(df: pd.DataFrame) -> None:
    # assemble the 2x2 from three sources (all resnet18/50ep/mean/seed42):
    # cosine rows (tag=optloss), adamw+mse (headline), sgd+mse (recipe csv)
    m = df[(df["tag"] == "optloss") |
           ((df["tag"] == "headline") & (df["optimizer"] == "adamw") &
            (df["loss"] == "mse") & (df["student"] == "resnet18") &
            (df["category"].isin(["fabric", "walnuts"])))].copy()
    rp = RES / "v2_recipe.csv"
    if rp.exists():
        r = pd.read_csv(rp)
        r = r[(r.optimizer == "sgd") & (r.loss == "mse") & (r.epochs == 50) &
              (r.fusion == "mean")]
        m = pd.concat([m, r], ignore_index=True)
    if len(m) < 8:
        print(f"optloss: {len(m)}/8 rows, skipped"); return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    combos = [("sgd", "mse"), ("sgd", "cosine"), ("adamw", "mse"), ("adamw", "cosine")]
    x = np.arange(len(combos)); w = 0.35
    for i, cat in enumerate(("fabric", "walnuts")):
        vals = [m[(m.optimizer == o) & (m.loss == l) & (m.category == cat)]
                ["px_auroc"].mean() for o, l in combos]
        ax.bar(x + i * w, vals, w, label=cat)
    ax.set_xticks(x + w / 2)
    ax.set_xticklabels([f"{o}\n{l}" for o, l in combos])
    ax.set_ylabel("pixel AUROC"); ax.grid(axis="y", alpha=0.3); ax.legend()
    ax.set_title("Optimizer x loss (ResNet-18 student)")
    fig.tight_layout(); fig.savefig(FIG / "optloss_matrix.png", dpi=DPI)
    plt.close(fig); print("wrote optloss_matrix.png")


def fig_threshold(df: pd.DataFrame) -> None:
    h = headline(df)
    sub = h[h["student"] == "resnet18"]
    if not len(sub):
        print("threshold fig: no resnet18 rows, skipped"); return
    x = np.arange(len(CATEGORIES)); w = 0.27
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (col, lab) in enumerate((("segf1_mu_pp", "train mu+2sigma (+morph)"),
                                    ("segf1_vq_pp", "val 99.9th pct (+morph)"),
                                    ("px_f1_oracle", "oracle upper bound"))):
        g = sub.groupby("category")[col].mean()
        vals = [g.get(c, np.nan) for c in CATEGORIES]
        ax.bar(x + i * w, vals, w, label=lab)
    ax.set_xticks(x + w); ax.set_xticklabels(CATEGORIES, rotation=20)
    ax.set_ylabel("SegF1"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Train-only threshold policies vs oracle (ResNet-18, 3-seed mean)")
    fig.tight_layout(); fig.savefig(FIG / "threshold_policies.png", dpi=DPI)
    plt.close(fig); print("wrote threshold_policies.png")


def fig_lighting(df: pd.DataFrame) -> None:
    sub = df[(df["tag"] == "headline") & (df["student"] == "resnet18")]
    if not len(sub):
        print("lighting fig: no rows, skipped"); return
    conds = ["regular", "overexposed", "underexposed"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for _, r in sub.iterrows():
        bl = json.loads(r["by_light"]) if isinstance(r["by_light"], str) else {}
        vals = [bl.get(c, {}).get("px_auroc", np.nan) for c in conds]
        ax.plot(conds, vals, marker="o", label=r["category"], alpha=0.75)
    ax.set_ylabel("pixel AUROC"); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Robustness across lighting conditions (ResNet-18 student)")
    fig.tight_layout(); fig.savefig(FIG / "lighting_robustness.png", dpi=DPI)
    plt.close(fig); print("wrote lighting_robustness.png")


def fig_fusion() -> None:
    p = RES / "v2_recipe.csv"
    if not p.exists():
        print("fusion fig: no recipe csv, skipped"); return
    m = pd.read_csv(p)
    m = m[(m.optimizer == "sgd") & (m.epochs == m.epochs.max())]
    if not len(m):
        print("fusion fig: no matching rows, skipped"); return
    cats = sorted(m.category.unique()); x = np.arange(len(cats)); w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, metric, name in ((axes[0], "px_auroc", "pixel AUROC"),
                             (axes[1], "aupro_005", "AU-PRO@0.05")):
        for i, f in enumerate(("mean", "prod")):
            vals = [m[(m.category == c) & (m.fusion == f)][metric].mean() for c in cats]
            ax.bar(x + i * w, vals, w, label=f"fusion={f}")
        ax.set_xticks(x + w / 2); ax.set_xticklabels(cats)
        ax.set_ylabel(name); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Layer-fusion ablation (same checkpoint)")
    fig.tight_layout(); fig.savefig(FIG / "fusion_ablation.png", dpi=DPI)
    plt.close(fig); print("wrote fusion_ablation.png")


def main() -> None:
    p = RES / "v2_results.csv"
    df = pd.read_csv(p) if p.exists() else pd.DataFrame()
    if len(df):
        fig_tradeoff(df); fig_per_category(df); fig_optloss(df)
        fig_threshold(df); fig_lighting(df)
    else:
        print("v2_results.csv missing — only recipe/qual figures generated")
    fig_qualitative(); fig_loss_curves(); fig_fusion()
    print("FIGURES DONE.")


if __name__ == "__main__":
    main()

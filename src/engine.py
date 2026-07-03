"""Unified train/eval engine (v2) — ONE recipe path for every model, so
comparisons are fair by construction (the v1 headline was trained with a
different recipe than its baseline; that is exactly what this file prevents).
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from common import set_seed
from core import anomaly_map, distillation_loss, image_score
from dataset import LIGHTING_CONDITIONS, MVTecAD2, clear_cache
from metrics import compute_all
from models import Teacher, build_student, count_params
from postprocess import musigma_threshold, postprocess, valquant_threshold

_TEACHER = None


def get_teacher(device: str) -> Teacher:
    global _TEACHER
    if _TEACHER is None:
        _TEACHER = Teacher().to(device).eval()
    return _TEACHER


def run_tag(category: str, cfg: dict) -> str:
    parts = [category, cfg["student"]]
    if cfg.get("use_cbam"):
        parts.append("cbam")
    parts += [cfg["optimizer"], cfg["loss"], f"s{cfg['seed']}"]
    return "_".join(parts)


def train_one(root: str, category: str, cfg: dict, ckpt_dir: str = "checkpoints"):
    set_seed(cfg["seed"])
    device = cfg["device"]
    ds = MVTecAD2(root, category, "train", image_size=cfg["image_size"])
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True,
                    num_workers=0, drop_last=True, pin_memory=True)

    teacher = get_teacher(device)
    student = build_student(cfg["student"], use_cbam=cfg.get("use_cbam", False)).to(device)

    if cfg["optimizer"] == "adamw":
        opt = torch.optim.AdamW(student.parameters(), lr=cfg["lr_adamw"],
                                weight_decay=cfg["wd_adamw"])
    elif cfg["optimizer"] == "sgd":
        opt = torch.optim.SGD(student.parameters(), lr=cfg["lr_sgd"],
                              momentum=0.9, weight_decay=cfg["wd_sgd"])
    else:
        raise ValueError(cfg["optimizer"])
    epochs = cfg["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp = bool(cfg.get("amp", True)) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    history = []
    student.train()
    t0 = time.time()
    for ep in range(epochs):
        ep_loss = 0.0
        for batch in dl:
            x = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=amp):
                with torch.no_grad():
                    tf = teacher(x)
                sf = student(x)
                loss = distillation_loss(sf, tf, cfg["loss"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ep_loss += loss.item()
        sched.step()
        history.append(ep_loss / max(len(dl), 1))
        if (ep + 1) % 10 == 0 or ep == 0 or ep == epochs - 1:
            print(f"  [{run_tag(category, cfg)}] ep {ep+1}/{epochs} "
                  f"loss={history[-1]:.5f}", flush=True)
    train_time = time.time() - t0

    tag = run_tag(category, cfg)
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    ckpt = Path(ckpt_dir) / f"{tag}.pth"
    torch.save({"student": student.state_dict(), "cfg": cfg,
                "loss_history": history, "train_time_s": train_time}, ckpt)
    return str(ckpt), history, train_time


@torch.no_grad()
def _collect_maps(model_pair, ds, cfg, max_n: int | None = None):
    """Anomaly maps (+ masks/labels/lighting) for a dataset split."""
    student, teacher = model_pair
    device, size = cfg["device"], cfg["image_size"]
    dl = DataLoader(ds, batch_size=cfg.get("eval_batch", 2), shuffle=False, num_workers=0)
    amaps, masks, labels, lights = [], [], [], []
    n = 0
    for batch in dl:
        x = batch["image"].to(device)
        am = anomaly_map(student(x), teacher(x), size, cfg["fusion"]).cpu().numpy()
        for i in range(am.shape[0]):
            amaps.append(gaussian_filter(am[i], sigma=cfg["sigma"]))
            masks.append(batch["mask"][i, 0].numpy().astype(np.uint8))
            labels.append(int(batch["label"][i]))
            lights.append(batch["lighting"][i])
            n += 1
        if max_n is not None and n >= max_n:
            break
    return amaps, masks, labels, lights


@torch.no_grad()
def evaluate_one(root: str, category: str, ckpt_path: str, cfg: dict,
                 qual_dir: str | None = None) -> dict:
    device = cfg["device"]
    teacher = get_teacher(device)
    student = build_student(cfg["student"], use_cbam=cfg.get("use_cbam", False)).to(device).eval()
    student.load_state_dict(torch.load(ckpt_path, map_location=device)["student"])
    pair = (student, teacher)

    # --- threshold statistics from NORMAL data only (train + validation) ---
    tr_amaps, _, _, _ = _collect_maps(
        pair, MVTecAD2(root, category, "train", cfg["image_size"]), cfg, max_n=100)
    va_amaps, _, _, _ = _collect_maps(
        pair, MVTecAD2(root, category, "validation", cfg["image_size"]), cfg, max_n=100)
    tr_scores = np.concatenate([a.ravel() for a in tr_amaps])
    va_scores = np.concatenate([a.ravel() for a in va_amaps])
    thr_mu = musigma_threshold(tr_scores, k=cfg["thr_k"])
    thr_vq = valquant_threshold(va_scores, q=cfg["thr_q"])

    # --- test_public ---
    amaps, masks, labels, lights = _collect_maps(
        pair, MVTecAD2(root, category, "test_public", cfg["image_size"]), cfg)
    pr_sp = [image_score(a) for a in amaps]
    row = compute_all(labels, pr_sp, masks, amaps, with_pro=True)

    gt_px = np.concatenate([m.ravel() for m in masks]).astype(np.uint8)
    for name, thr in (("mu", thr_mu), ("vq", thr_vq)):
        raw = np.concatenate([(a > thr).astype(np.uint8).ravel() for a in amaps])
        pp = np.concatenate([postprocess(a, thr, cfg["pp_radius"]).ravel() for a in amaps])
        row[f"segf1_{name}_raw"] = float(f1_score(gt_px, raw, zero_division=0))
        row[f"segf1_{name}_pp"] = float(f1_score(gt_px, pp, zero_division=0))
        row[f"thr_{name}"] = float(thr)

    # --- per-lighting pixel/image AUROC (robustness diagnostic) ---
    grp = defaultdict(lambda: {"gt": [], "pr": [], "m": [], "a": []})
    for g, p, m, a, l in zip(labels, pr_sp, masks, amaps, lights):
        grp[l]["gt"].append(g); grp[l]["pr"].append(p)
        grp[l]["m"].append(m); grp[l]["a"].append(a)
    by_light = {}
    for l in LIGHTING_CONDITIONS:
        if l in grp and len(set(grp[l]["gt"])) > 1:
            r = compute_all(grp[l]["gt"], grp[l]["pr"], grp[l]["m"], grp[l]["a"],
                            with_pro=False)
            by_light[l] = {k: round(v, 4) for k, v in r.items()}
    row["by_light"] = json.dumps(by_light)

    # --- qualitative maps (a few bad images) ---
    if qual_dir:
        keep = [i for i, lb in enumerate(labels) if lb == 1][:6]
        if keep:
            Path(qual_dir).mkdir(parents=True, exist_ok=True)
            ds = MVTecAD2(root, category, "test_public", cfg["image_size"])
            np.savez_compressed(
                Path(qual_dir) / f"{run_tag(category, cfg)}_qual.npz",
                imgs=np.stack([ds[i]["image"].numpy() for i in keep]),
                masks=np.stack([masks[i] for i in keep]),
                amaps=np.stack([amaps[i] for i in keep]))
    return row


def run_experiment(root: str, category: str, cfg: dict,
                   ckpt_dir: str = "checkpoints",
                   qual_dir: str | None = None) -> dict:
    """Train + evaluate one (category, config); returns a flat CSV row."""
    clear_cache()  # per-category image cache; avoid unbounded RAM growth
    ckpt, history, train_time = train_one(root, category, cfg, ckpt_dir)
    row = evaluate_one(root, category, ckpt, cfg, qual_dir)
    meta = dict(category=category, student=cfg["student"],
                cbam=int(bool(cfg.get("use_cbam"))), optimizer=cfg["optimizer"],
                loss=cfg["loss"], fusion=cfg["fusion"], epochs=cfg["epochs"],
                image_size=cfg["image_size"], seed=cfg["seed"],
                params_M=round(count_params(
                    build_student(cfg["student"], cfg.get("use_cbam", False))), 3),
                train_time_s=round(train_time, 1),
                final_loss=round(history[-1], 5), ckpt=ckpt)
    meta.update({k: (round(v, 4) if isinstance(v, float) else v)
                 for k, v in row.items()})
    return meta

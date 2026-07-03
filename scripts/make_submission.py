"""Build the MVTec AD 2 leaderboard submission (rolling benchmark).

Model: headline ResNet-18 student (adamw/mse/50ep/seed42), mean fusion,
Gaussian sigma=4, at 512x512 output size (server bilinear-upscales — Tip 1).
Threshold: train-only mu+2sigma per category; thresholded masks additionally
get the SuperADD-style morphological post-processing.

Output structure (per the official submission page):
  submission/anomaly_images/<cat>/test_private/###_regular.tiff        float16
  submission/anomaly_images/<cat>/test_private_mixed/###_mixed.tiff    float16
  submission/anomaly_images_thresholded/.../###_(regular|mixed).png    {0,255}
  -> packed into results/submission.tar.gz
Index ### = position in the sorted original filename list (000..N-1).
"""
from __future__ import annotations

import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import set_seed  # noqa: E402
import numpy as np  # noqa: E402
import cv2  # noqa: E402
import tifffile  # noqa: E402
import torch  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from core import anomaly_map  # noqa: E402
from dataset import CATEGORIES, MVTecAD2, clear_cache  # noqa: E402
from models import Teacher, build_student  # noqa: E402
from postprocess import musigma_threshold, postprocess  # noqa: E402

DATA = ROOT / "data_cache" / "512"
CKPT = ROOT / "checkpoints"
SUB = ROOT / "submission"
SIZE, DEV, SIGMA, THR_K, PP_RADIUS = 512, "cuda", 4, 2.0, 12

EXPECTED = {  # official per-category private counts (submission page)
    "can": 321, "fabric": 314, "fruit_jelly": 255, "rice": 277,
    "sheet_metal": 142, "vial": 276, "wallplugs": 232, "walnuts": 228,
}


@torch.no_grad()
def maps_for(student, teacher, ds, max_n=None):
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
    out, n = [], 0
    for b in dl:
        x = b["image"].to(DEV)
        am = anomaly_map(student(x), teacher(x), SIZE, "mean").cpu().numpy()
        for i in range(am.shape[0]):
            out.append(gaussian_filter(am[i], sigma=SIGMA))
            n += 1
        if max_n and n >= max_n:
            break
    return out


def main() -> None:
    set_seed(42)
    teacher = Teacher().to(DEV).eval()
    t0 = time.time()
    for cat in CATEGORIES:
        clear_cache()
        student = build_student("resnet18").to(DEV).eval()
        ck = CKPT / f"{cat}_resnet18_adamw_mse_s42.pth"
        student.load_state_dict(torch.load(ck, map_location=DEV)["student"])

        tr = maps_for(student, teacher,
                      MVTecAD2(DATA, cat, "train", SIZE), max_n=100)
        thr = musigma_threshold(np.concatenate([a.ravel() for a in tr]), k=THR_K)

        for split, suffix in (("test_private", "regular"),
                              ("test_private_mixed", "mixed")):
            ds = MVTecAD2(DATA, cat, split, SIZE)
            assert len(ds) == EXPECTED[cat], \
                f"{cat}/{split}: {len(ds)} images, expected {EXPECTED[cat]}"
            amaps = maps_for(student, teacher, ds)
            d_tiff = SUB / "anomaly_images" / cat / split
            d_png = SUB / "anomaly_images_thresholded" / cat / split
            d_tiff.mkdir(parents=True, exist_ok=True)
            d_png.mkdir(parents=True, exist_ok=True)
            for i, a in enumerate(amaps):
                tifffile.imwrite(d_tiff / f"{i:03d}_{suffix}.tiff",
                                 a.astype(np.float16))
                mask = postprocess(a, thr, PP_RADIUS) * 255
                cv2.imwrite(str(d_png / f"{i:03d}_{suffix}.png"),
                            mask.astype(np.uint8))
        print(f"[{cat}] thr={thr:.4f} done ({time.time()-t0:.0f}s)", flush=True)

    # verify completeness, then pack
    for cat, n in EXPECTED.items():
        for split, suffix in (("test_private", "regular"),
                              ("test_private_mixed", "mixed")):
            for kind, ext in (("anomaly_images", "tiff"),
                              ("anomaly_images_thresholded", "png")):
                got = len(list((SUB / kind / cat / split).glob(f"*.{ext}")))
                assert got == n, f"{kind}/{cat}/{split}: {got} != {n}"
    print("structure verified: all counts match the official protocol", flush=True)

    out = ROOT / "results" / "submission.tar.gz"
    with tarfile.open(out, "w:gz") as tar:
        tar.add(SUB / "anomaly_images", arcname="anomaly_images")
        tar.add(SUB / "anomaly_images_thresholded",
                arcname="anomaly_images_thresholded")
    print(f"wrote {out} ({out.stat().st_size/1e6:.0f} MB, "
          f"{time.time()-t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()

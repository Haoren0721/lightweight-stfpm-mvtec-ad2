"""One-time I/O optimisation: pre-resize the dataset to 512x512 on disk.

Mirrors the original directory structure at data_cache/512/, so MVTecAD2 can
point straight at it. PIL resize outputs uint8, so tensors produced from the
cached PNGs are bit-identical to resizing the originals at load time — this
changes nothing scientifically, it only removes the ~1.2 s/image decode cost
of the 8-megapixel originals. Masks are resized with NEAREST (binary-safe).

Covers train/validation/test_public (+ ground truth) for all 8 categories.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "mvtec_ad_2" / "mvtec_ad_2"
DST = ROOT / "data_cache" / "512"
SIZE = 512
CATEGORIES = ["can", "fabric", "fruit_jelly", "rice",
              "sheet_metal", "vial", "wallplugs", "walnuts"]
SUBDIRS = [  # (relative dir, is_mask)
    ("train/good", False),
    ("validation/good", False),
    ("test_public/good", False),
    ("test_public/bad", False),
    ("test_public/ground_truth/bad", True),
    ("test_private", False),         # leaderboard submission inference
    ("test_private_mixed", False),
]


def convert(args: tuple[str, str, bool]) -> int:
    src, dst, is_mask = args
    dst = Path(dst)
    if dst.exists():
        return 0
    img = Image.open(src)
    if is_mask:
        out = img.convert("L").resize((SIZE, SIZE), Image.NEAREST)
    else:
        out = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst)
    return 1


def main() -> None:
    jobs = []
    for cat in CATEGORIES:
        for sub, is_mask in SUBDIRS:
            for p in sorted((SRC / cat / sub).glob("*.png")):
                jobs.append((str(p), str(DST / cat / sub / p.name), is_mask))
    print(f"{len(jobs)} files to process -> {DST}", flush=True)
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, n in enumerate(ex.map(convert, jobs, chunksize=16)):
            done += n
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"done: {done} new, {len(jobs)-done} already cached, "
          f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

"""MVTec AD 2 dataset loader (v2).

Layout per category (``<root>/<category>/``)::

    train/good/*.png                               normal train images
    validation/good/*.png                          normal validation images
    test_public/{good,bad}/*.png                   labelled test images
    test_public/ground_truth/bad/<stem>_mask.png   pixel masks for bad images
    test_private{,_mixed}/*.png                    unlabeled (online benchmark)

Filenames encode a lighting condition ``<id>_<lighting>.png`` with lighting in
{regular, overexposed, underexposed, shift_1, shift_2, shift_3}; we parse it so
robustness can be reported per condition.

Images are high-resolution and non-square; we square-resize to ``image_size``
(STFPM/anomalib convention). Single-channel categories are converted to RGB so
ImageNet-pretrained teachers work.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

from common import os  # noqa: F401  (ensures env setup runs first)

CATEGORIES = [
    "can", "fabric", "fruit_jelly", "rice",
    "sheet_metal", "vial", "wallplugs", "walnuts",
]
LIGHTING_CONDITIONS = [
    "regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3",
]
SPLITS = ["train", "validation", "test_public", "test_private", "test_private_mixed"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Decode+resize each PNG once; reuse across epochs/runs (num_workers=0 only).
# Stored as uint8 (images) / bool (masks) — 4x smaller than float tensors, so
# two experiment shards fit in 16 GB RAM. Normalisation happens on access and
# is bit-identical to the ToTensor+Normalize pipeline.
_TENSOR_CACHE: dict = {}

_MEAN_T = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_STD_T = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def parse_lighting(filename: str) -> str:
    stem = Path(filename).stem
    for cond in LIGHTING_CONDITIONS:
        if stem.endswith(cond):
            return cond
    return "regular"


class MVTecAD2(Dataset):
    """One (category, split). Items: image (3xSxS, ImageNet-norm), label
    (0 good / 1 bad / -1 unknown), mask (1xSxS in {0,1}), lighting, path."""

    def __init__(self, root: str | Path, category: str, split: str = "train",
                 image_size: int = 512):
        assert category in CATEGORIES, f"unknown category: {category}"
        assert split in SPLITS, f"unknown split: {split}"
        self.root, self.category, self.split = Path(root), category, split
        self.image_size = image_size
        self.img_resize = T.Resize((image_size, image_size), antialias=True)
        self.mask_resize = T.Resize((image_size, image_size),
                                    interpolation=T.InterpolationMode.NEAREST)
        self.samples = self._build_index()

    def _build_index(self) -> list[dict]:
        cat = self.root / self.category
        items: list[dict] = []
        if self.split in ("train", "validation"):
            for p in sorted((cat / self.split / "good").glob("*.png")):
                items.append(dict(path=str(p), label=0, mask=None,
                                  lighting=parse_lighting(p.name)))
        elif self.split == "test_public":
            for p in sorted((cat / "test_public" / "good").glob("*.png")):
                items.append(dict(path=str(p), label=0, mask=None,
                                  lighting=parse_lighting(p.name)))
            gt = cat / "test_public" / "ground_truth" / "bad"
            for p in sorted((cat / "test_public" / "bad").glob("*.png")):
                mp = gt / f"{p.stem}_mask.png"
                items.append(dict(path=str(p), label=1,
                                  mask=str(mp) if mp.exists() else None,
                                  lighting=parse_lighting(p.name)))
        else:  # unlabeled private splits
            for p in sorted((cat / self.split).glob("*.png")):
                items.append(dict(path=str(p), label=-1, mask=None,
                                  lighting=parse_lighting(p.name)))
        return items

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        key = (s["path"], self.image_size)
        u8 = _TENSOR_CACHE.get(key)
        if u8 is None:
            img = self.img_resize(Image.open(s["path"]).convert("RGB"))
            u8 = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)
            _TENSOR_CACHE[key] = u8
        # == ToTensor()+Normalize(): /255 then (x-mean)/std, bit-identical
        x = u8.float().div_(255.0).sub_(_MEAN_T).div_(_STD_T)
        if s["mask"] is not None:
            mkey = (s["mask"], self.image_size)
            mb = _TENSOR_CACHE.get(mkey)
            if mb is None:
                m = self.mask_resize(Image.open(s["mask"]).convert("L"))
                mb = torch.from_numpy(np.asarray(m, dtype=np.uint8).copy() > 127)
                _TENSOR_CACHE[mkey] = mb
            mask = mb.unsqueeze(0).float()
        else:
            mask = torch.zeros(1, self.image_size, self.image_size)
        return dict(image=x, label=s["label"], mask=mask,
                    lighting=s["lighting"], path=s["path"])


def clear_cache() -> None:
    _TENSOR_CACHE.clear()

"""Shared environment setup + reproducibility utilities (v2 pipeline)."""
from __future__ import annotations

import os

# torch + opencv + numpy(MKL) can each pull in an OpenMP runtime on Windows,
# which aborts with "OMP: Error #15". Allow the duplicate to coexist.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Seed all RNGs + deterministic cuDNN (matches the VAND reference repos).

    Not bit-exact (bilinear upsampling has no deterministic CUDA kernel) but
    removes cuDNN autotuner nondeterminism so runs are reproducible.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

"""Reproducibility and device helpers shared by every script."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (CPU and CUDA) RNGs.

    Args:
        seed: Integer seed applied to every RNG.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    """Turn a ``--device`` flag value into a ``torch.device``.

    Args:
        device: One of ``"auto"``, ``"cpu"``, ``"cuda"``. ``"auto"`` picks CUDA when available.

    Returns:
        The resolved device.
    """
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"device must be auto/cpu/cuda, got {device!r}")
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return torch.device(device)

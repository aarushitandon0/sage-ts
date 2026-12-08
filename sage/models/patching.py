"""Split univariate series into overlapping patches."""

from __future__ import annotations

import torch


def num_patches(L: int, patch_len: int = 16, stride: int = 8) -> int:
    """Number of patches N = (L - patch_len) // stride + 1 (no padding)."""
    if L < patch_len:
        raise ValueError(f"L={L} shorter than patch_len={patch_len}")
    return (L - patch_len) // stride + 1


def make_patches(x: torch.Tensor, patch_len: int = 16, stride: int = 8) -> torch.Tensor:
    """Unfold (B', L) into (B', N, patch_len) patches without padding.

    Args:
        x: Tensor of shape (B', L).
        patch_len: Patch length P.
        stride: Step between patch starts.

    Returns:
        Tensor of shape (B', N, P) with N = (L - patch_len) // stride + 1.
    """
    num_patches(x.shape[-1], patch_len, stride)  # validates L >= patch_len
    return x.unfold(-1, patch_len, stride)

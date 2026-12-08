"""Causal stationary Haar wavelet burstiness score (no gradients, CPU/GPU friendly).

Level-j detail at time t (window w = 2^(j-1)):

    d_j(t) = (mean(x[t-w+1 .. t]) - mean(x[t-2w+1 .. t-w])) / sqrt(2)

implemented as one conv1d with fixed filters stored as a buffer, with replicate padding
on the left so the output keeps length L and d_j(t) depends only on x[..t].

Burstiness per step: score_t = max_j |d_j(t)| / scale_j with
scale_j = max(median_t |d_j(t)|, floor). The median is taken over the whole input window,
so the *score* at t depends on the window-level scale (which uses all of the window) while
the *detail coefficients* are strictly causal. The window is always the model's lookback,
so no horizon value ever reaches this module.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from sage.models.patching import make_patches


def haar_filters(levels: int = 3) -> torch.Tensor:
    """Causal Haar detail filters for levels 1..levels.

    Returns:
        Tensor (levels, 1, 2**levels). Row j-1 holds level j: taps for the most recent
        2^(j-1) steps are +1/(w*sqrt2), the 2^(j-1) steps before are -1/(w*sqrt2), the
        (older) remainder is zero.
    """
    K = 2**levels
    w_all = torch.zeros(levels, 1, K)
    for j in range(1, levels + 1):
        w = 2 ** (j - 1)
        c = 1.0 / (w * math.sqrt(2.0))
        w_all[j - 1, 0, K - w :] = c  # recent block (conv1d is cross-correlation)
        w_all[j - 1, 0, K - 2 * w : K - w] = -c  # previous block
    return w_all


class HaarDetail(nn.Module):
    """Stationary (undecimated) causal Haar detail coefficients via a fixed conv1d.

    Args:
        levels: Number of detail levels.
    """

    def __init__(self, levels: int = 3) -> None:
        super().__init__()
        self.levels = levels
        self.register_buffer("filters", haar_filters(levels), persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (B', L) to detail coefficients (B', levels, L)."""
        K = self.filters.shape[-1]
        xp = F.pad(x.unsqueeze(1), (K - 1, 0), mode="replicate")
        return F.conv1d(xp, self.filters.to(x.dtype))


class WaveletBurstiness(nn.Module):
    """Per-step and per-patch burstiness scores (no gradients).

    Args:
        levels: Haar levels.
        floor: Lower bound on each level's median scale (prevents inf/NaN on flat input).
        patch_len: Patch length for :meth:`per_patch`.
        stride: Patch stride for :meth:`per_patch`.
    """

    def __init__(self, levels: int = 3, floor: float = 1e-2, patch_len: int = 16, stride: int = 8) -> None:
        super().__init__()
        self.haar = HaarDetail(levels)
        self.floor = floor
        self.patch_len = patch_len
        self.stride = stride

    @torch.no_grad()
    def per_step(self, x: torch.Tensor) -> torch.Tensor:
        """(B', L) instance-normalised input -> (B', L) burstiness per step."""
        d = self.haar(x.detach()).abs()  # (B', levels, L)
        scale = d.median(dim=-1, keepdim=True).values.clamp_min(self.floor)
        return (d / scale).amax(dim=1)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B', L) -> (B', N): max of the per-step score inside each patch."""
        return make_patches(self.per_step(x), self.patch_len, self.stride).amax(dim=-1)


_CACHE: dict[tuple, WaveletBurstiness] = {}


def _get(levels: int, floor: float, patch_len: int, stride: int, device: torch.device) -> WaveletBurstiness:
    key = (levels, floor, patch_len, stride, str(device))
    if key not in _CACHE:
        _CACHE[key] = WaveletBurstiness(levels, floor, patch_len, stride).to(device)
    return _CACHE[key]


def haar_details(x: torch.Tensor, levels: int = 3) -> torch.Tensor:
    """Causal stationary Haar details of (B', L) input -> (B', levels, L)."""
    return _get(levels, 1e-2, 1, 1, x.device).haar(x)


def burstiness_per_step(x: torch.Tensor, levels: int = 3, floor: float = 1e-2) -> torch.Tensor:
    """Burstiness score per step.

    Args:
        x: (B', L) instance-normalised series.
        levels: Haar levels.
        floor: Minimum per-level scale.

    Returns:
        (B', L) scores: max over levels of |d_j(t)| / max(median_t |d_j|, floor).
    """
    return _get(levels, floor, 1, 1, x.device).per_step(x)


def burstiness_per_patch(
    x: torch.Tensor, patch_len: int = 16, stride: int = 8, levels: int = 3, floor: float = 1e-2
) -> torch.Tensor:
    """Burstiness score per patch: per-step score, patched, then MAX within each patch.

    Max (not mean) so a single-step spike is not diluted by its calm neighbours.

    Args:
        x: (B', L) instance-normalised series.
        patch_len: Patch length.
        stride: Patch stride.
        levels: Haar levels.
        floor: Minimum per-level scale.

    Returns:
        (B', N) scores.
    """
    return _get(levels, floor, patch_len, stride, x.device)(x)

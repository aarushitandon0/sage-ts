"""Reversible instance normalisation (Kim et al., 2022)."""

from __future__ import annotations

import torch
from torch import nn


class RevIN(nn.Module):
    """Per-instance normalisation over the time axis, reversible after forecasting.

    ``forward(x, "norm")`` stores the per-instance mean/std of ``x`` (B, L, C) over L and
    returns the normalised input; ``forward(y, "denorm")`` maps a forecast (B, H, C) back
    using the stored statistics.

    Args:
        num_features: Number of channels C.
        eps: Variance floor for numerical stability.
        affine: If True, learn a per-channel scale and shift applied after normalising.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))
        self.mean: torch.Tensor | None = None
        self.stdev: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """Normalise or denormalise ``x`` of shape (B, T, C)."""
        if mode == "norm":
            self.mean = x.mean(dim=1, keepdim=True).detach()
            self.stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        if mode == "denorm":
            if self.mean is None or self.stdev is None:
                raise RuntimeError("call RevIN(x, 'norm') before 'denorm'")
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
            return x * self.stdev + self.mean
        raise ValueError(f"mode must be 'norm' or 'denorm', got {mode!r}")

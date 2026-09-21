"""Building blocks shared by the baselines and SAGE-TS (identical code for a fair comparison)."""

from __future__ import annotations

import torch
from torch import nn

from sage.models.patching import make_patches, num_patches


class PatchEmbedding(nn.Module):
    """Patch a (B', L) series and embed each patch: Linear(P -> d) + learnable positions.

    Args:
        L: Lookback length.
        patch_len: Patch length P.
        stride: Patch stride.
        d_model: Token width d.
    """

    def __init__(self, L: int, patch_len: int, stride: int, d_model: int) -> None:
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = num_patches(L, patch_len, stride)
        self.proj = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B', L) -> (B', N, d)."""
        return self.proj(make_patches(x, self.patch_len, self.stride)) + self.pos


class FeedForward(nn.Module):
    """Position-wise MLP: Linear(d, d_ff) -> GELU -> dropout -> Linear(d_ff, d).

    Args:
        d_model: Token width.
        d_ff: Hidden width.
        dropout: Dropout after the activation.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(..., d) -> (..., d)."""
        return self.net(x)


class FlattenHead(nn.Module):
    """Flatten (B', N, d) -> dropout -> Linear(N*d -> H).

    Args:
        n_patches: N.
        d_model: d.
        H: Forecast horizon.
        dropout: Dropout on the flattened features.
    """

    def __init__(self, n_patches: int, d_model: int, H: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.linear = nn.Linear(n_patches * d_model, H)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """(B', N, d) -> (B', H)."""
        return self.linear(self.drop(h.flatten(1)))


def fold_channels(x: torch.Tensor) -> torch.Tensor:
    """(B, L, C) -> (B*C, L), channel-independent."""
    B, L, C = x.shape
    return x.permute(0, 2, 1).reshape(B * C, L)


def unfold_channels(y: torch.Tensor, B: int, C: int) -> torch.Tensor:
    """(B*C, H) -> (B, H, C)."""
    return y.reshape(B, C, -1).permute(0, 2, 1)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

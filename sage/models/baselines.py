"""Single-expert patch forecasters: mamba_only and transformer_only (PatchTST-style)."""

from __future__ import annotations

import torch
from torch import nn

from sage.models.dlinear import DLinear
from sage.models.experts import MambaExpert, TransformerExpert
from sage.models.layers import FeedForward, FlattenHead, PatchEmbedding, fold_channels, unfold_channels
from sage.models.revin import RevIN

EXPERTS = ("mamba", "transformer")


class ExpertLayer(nn.Module):
    """Pre-LN block: h + drop(expert(LN(h))), then h + drop(FFN(LN(h)))."""

    def __init__(self, expert: nn.Module, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.expert = expert
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """(B', N, d) -> (B', N, d)."""
        h = h + self.drop(self.expert(self.norm1(h)))
        return h + self.drop(self.ffn(self.norm2(h)))


class PatchForecaster(nn.Module):
    """RevIN -> channel-independent patches -> n_layers x [expert, FFN] -> flatten head.

    Args:
        expert: ``"mamba"`` or ``"transformer"``.
        L: Lookback length.
        H: Horizon.
        patch_len: Patch length.
        stride: Patch stride.
        d_model: Token width.
        n_layers: Number of blocks.
        d_ff: FFN hidden width.
        dropout: Dropout rate.
        n_heads: Attention heads (transformer expert only).
        linear_skip: Add a DLinear forecast of the RevIN-normalised lookback to the deep forecast
            (the same skip path as ``SAGETS(linear_skip=True)``; used as its control).
    """

    def __init__(
        self,
        expert: str,
        L: int,
        H: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        n_heads: int = 8,
        linear_skip: bool = False,
    ) -> None:
        super().__init__()
        if expert not in EXPERTS:
            raise ValueError(f"expert must be one of {EXPERTS}, got {expert!r}")
        self.expert_type, self.L, self.H = expert, L, H
        self.revin = RevIN(num_features=1, affine=False)  # stats are per (instance, channel)
        self.embed = PatchEmbedding(L, patch_len, stride, d_model)

        def make_expert() -> nn.Module:
            if expert == "mamba":
                return MambaExpert(d_model)
            return TransformerExpert(d_model, n_heads, dropout)

        self.layers = nn.ModuleList(ExpertLayer(make_expert(), d_model, d_ff, dropout) for _ in range(n_layers))
        self.head = FlattenHead(self.embed.n_patches, d_model, H, dropout)
        self.linear = DLinear(L, H) if linear_skip else None  # no state-dict keys when off

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, C) -> (B, H, C)."""
        B, _, C = x.shape
        xn = self.revin(x, "norm")
        h = self.embed(fold_channels(xn))
        for layer in self.layers:
            h = layer(h)
        out = unfold_channels(self.head(h), B, C)
        if self.linear is not None:
            out = out + self.linear(xn)
        return self.revin(out, "denorm")

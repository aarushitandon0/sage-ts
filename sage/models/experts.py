"""Sequence-mixing experts over patch tokens: Mamba (mambapy) and multi-head self-attention.

Both return the *delta* only (no residual, no norm); callers add residual/pre-LN.

mambapy API (read from the installed source, mambapy 1.2.0, ``mambapy/mamba.py``):
``MambaConfig(d_model, n_layers, d_state=16, expand_factor=2, d_conv=4, ...)`` and
``MambaBlock(config)`` is the bare mixer (B, L, D) -> (B, L, D); ``ResidualBlock`` is the one
that adds RMSNorm + residual, so we use ``MambaBlock`` directly. ``n_layers`` is required by
the dataclass but unused by a single ``MambaBlock``.
"""

from __future__ import annotations

import torch
from mambapy.mamba import MambaBlock, MambaConfig
from torch import nn


class MambaExpert(nn.Module):
    """Selective state-space mixer (pure PyTorch parallel scan, runs on CPU).

    Args:
        d_model: Token width d.
        d_state: SSM state size N.
        expand: Inner expansion factor E (mambapy ``expand_factor``).
        d_conv: Depthwise causal conv width.
    """

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, d_conv: int = 4) -> None:
        super().__init__()
        cfg = MambaConfig(d_model=d_model, n_layers=1, d_state=d_state, expand_factor=expand, d_conv=d_conv)
        self.mixer = MambaBlock(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B', N, d) -> (B', N, d)."""
        return self.mixer(x)


class TransformerExpert(nn.Module):
    """Multi-head self-attention returning the attention output (no residual).

    Args:
        d_model: Token width d.
        n_heads: Number of attention heads.
        dropout: Attention-weight dropout.
    """

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B', N, d) -> (B', N, d)."""
        return self.attn(x, x, x, need_weights=False)[0]

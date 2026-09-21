"""Shared test utilities."""

from __future__ import annotations

import math

import torch
from torch import nn


def sine_batch(B: int = 32, L: int = 96, H: int = 96, C: int = 7, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """A learnable batch: per-(sample, channel) sinusoids with random period/phase/offset + noise."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(L + H, dtype=torch.float32)
    period = 12 + 36 * torch.rand(B, 1, C, generator=g)
    phase = 2 * math.pi * torch.rand(B, 1, C, generator=g)
    amp = 0.5 + torch.rand(B, 1, C, generator=g)
    off = torch.randn(B, 1, C, generator=g)
    s = off + amp * torch.sin(2 * math.pi * t[None, :, None] / period + phase)
    s = s + 0.02 * torch.randn(s.shape, generator=g)
    return s[:, :L], s[:, L:]


def overfit(model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int = 300, lr: float = 1e-3) -> float:
    """Train on one batch; return the final MSE (eval mode)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        loss = model.training_loss(x, y) if hasattr(model, "training_loss") else nn.functional.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return nn.functional.mse_loss(model(x), y).item()

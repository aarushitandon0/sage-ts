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


TINY_MODEL_CFG = {"patch_len": 16, "stride": 8, "d_model": 16, "n_layers": 1, "d_ff": 32, "n_heads": 2, "dropout": 0.0}


def write_run(run_dir, model: str = "sage_ts", router: str | None = "learned", L: int = 96, H: int = 96,
              dataset: str = "ETTh1", max_rows: int | None = 2000, seed: int = 0):
    """Save an untrained tiny model as ``run_dir/best.pt`` plus ``meta.json`` (the layout run_grid.py writes)."""
    import json
    from pathlib import Path

    from sage.models.factory import build_model
    from sage.utils.config import DEFAULTS

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    m = build_model(model, L, H, TINY_MODEL_CFG, router=router, sage_cfg=DEFAULTS["sage"], seed=seed)
    torch.save({"model": m.state_dict()}, run_dir / "best.pt")
    meta = {"dataset": dataset, "model": model, "router": router, "L": L, "H": H, "seed": seed,
            "model_cfg": TINY_MODEL_CFG, "sage_cfg": DEFAULTS["sage"], "max_rows": max_rows}
    (run_dir / "meta.json").write_text(json.dumps(meta))
    return m, meta

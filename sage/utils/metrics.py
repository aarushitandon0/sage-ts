"""Forecast error metrics (computed on whatever scale the inputs are on)."""

from __future__ import annotations

import torch


def mse(pred: torch.Tensor, y: torch.Tensor) -> float:
    """Mean squared error over all elements."""
    return torch.mean((pred - y) ** 2).item()


def mae(pred: torch.Tensor, y: torch.Tensor) -> float:
    """Mean absolute error over all elements."""
    return torch.mean(torch.abs(pred - y)).item()


def _masked_mean(err: torch.Tensor, mask: torch.Tensor) -> float:
    n = mask.sum()
    if n == 0:
        return float("nan")
    return (err * mask).sum().item() / n.item()


def masked_mse(
    pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, calm_mask: torch.Tensor | None = None
) -> dict[str, float]:
    """MSE split into spike-window steps and calm steps.

    Args:
        pred: (B, H) or (B, H, C) forecasts.
        y: Targets, same shape as ``pred``.
        mask: (B, H) bool, True on spike-window steps (broadcast over channels).
        calm_mask: Optional (B, H) bool of calm steps; defaults to ``~mask``. Pass it when
            some non-masked steps are not calm (e.g. Task B primaries).

    Returns:
        ``{"spike": mse over mask, "calm": mse over calm steps}``; NaN if a set is empty.
    """
    if calm_mask is None:
        calm_mask = ~mask
    err = (pred - y) ** 2
    if err.dim() == 3:
        mask = mask.unsqueeze(-1).expand_as(err)
        calm_mask = calm_mask.unsqueeze(-1).expand_as(err)
    return {"spike": _masked_mean(err, mask.float()), "calm": _masked_mean(err, calm_mask.float())}

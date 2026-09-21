"""Post-hoc helpers shared by the figure script and the demo app (no training, no leakage).

Burstiness here is computed exactly as inside the model: the window is standardised per channel
(RevIN, no affine) and scored by :func:`sage.models.wavelet.burstiness_per_step`. Only the lookback
window is ever scored.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from sage.data.ett import load_scaled
from sage.models.patching import num_patches
from sage.models.wavelet import burstiness_per_step


def step_burstiness(window: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Per-step burstiness of one channel's lookback window.

    Args:
        window: (L,) values on the dataset's normalised scale.
        eps: Variance floor, as in RevIN.

    Returns:
        (L,) scores.
    """
    x = torch.as_tensor(np.asarray(window, dtype=np.float32))
    z = (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + eps)
    return burstiness_per_step(z[None])[0].numpy()


def patch_burstiness(window: np.ndarray, patch_len: int = 16, stride: int = 8) -> np.ndarray:
    """Per-patch burstiness (max of the per-step score inside each patch), shape (N,)."""
    s = step_burstiness(window)
    n = num_patches(len(s), patch_len, stride)
    return np.array([s[i * stride : i * stride + patch_len].max() for i in range(n)])


def patch_edges(L: int, patch_len: int = 16, stride: int = 8) -> np.ndarray:
    """Time-axis cell edges (N+1,) for drawing one strip cell per patch (cells tile the window, centred on patches)."""
    n = num_patches(L, patch_len, stride)
    return (patch_len - stride) / 2 + stride * np.arange(n + 1)


def train_threshold(dataset: str, channel: int, L: int, quantile: float = 99.0, max_rows: int | None = None) -> float:
    """Burstiness threshold = ``quantile``-th percentile of per-step scores over the TRAIN split only.

    Scores come from non-overlapping length-``L`` train windows of ``channel``.

    Args:
        dataset: ``ETTh1`` or ``ETTm1``.
        channel: Channel index.
        L: Lookback length.
        quantile: Percentile in [0, 100].
        max_rows: Optional row cap (smoke tests only).
    """
    data, borders, _ = load_scaled(dataset, L, max_rows=max_rows)
    s, e = borders["train"]
    x = data[s:e, channel]
    scores = [step_burstiness(x[i : i + L]) for i in range(0, len(x) - L + 1, L)]
    return float(np.percentile(np.concatenate(scores), quantile))


@torch.no_grad()
def sage_aux(model: nn.Module, x: np.ndarray, device: str | torch.device = "cpu") -> tuple[np.ndarray, dict]:
    """Run a SAGE-TS model with routing diagnostics.

    Args:
        model: A ``SAGETS`` model in eval mode.
        x: (B, L, C) windows.
        device: Device of the model.

    Returns:
        (forecast (B, H, C), dict with ``burstiness`` (B, C, N) and ``gates`` (n_layers, B, C, N)).
    """
    xt = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
    B, _, C = xt.shape
    y, aux = model(xt, return_aux=True)
    n = aux["burstiness"].shape[-1]
    return y.cpu().numpy(), {
        "burstiness": aux["burstiness"].reshape(B, C, n).cpu().numpy(),
        "gates": np.stack([g.reshape(B, C, n).cpu().numpy() for g in aux["gates"]]),
    }


@torch.no_grad()
def forecast(model: nn.Module, x: np.ndarray, device: str | torch.device = "cpu") -> np.ndarray:
    """Forecast (B, H, C) from (B, L, C) windows with any model."""
    return model(torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)).cpu().numpy()

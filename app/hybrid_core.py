"""Hybrid-engine analytics for the dashboard: routing, backtests and prediction bands.

Everything here explains or evaluates the Mamba-Transformer hybrid on the data the user is
looking at, with the checkpoints already trained (no training happens in the app):

* :func:`routing_timeline` maps every SAGE-TS patch gate back to the time steps it covers, so the
  dashboard can show which expert handled which part of the series;
* :func:`routing_stats` summarises the gates (Transformer share, correlation with burstiness);
* :func:`backtest` runs rolling-origin forecasts for every model on the focused channel and reports
  the error overall and on calm vs bursty windows, next to a seasonal-naive reference;
* :func:`prediction_band` turns backtest residuals into an empirical P10-P90 band;
* :func:`demand_breaches` lists the forecast steps above a contracted demand limit.

Only lookback rows reach the models; horizon rows are used for scoring only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from sage.utils.analysis import forecast, sage_aux, step_burstiness

NAIVE_LABEL = "naive (repeat last day)"


@dataclass
class RoutingTimeline:
    """Per-step gates and burstiness of one channel (NaN where no patch covers a step)."""

    gates: np.ndarray       # (n_layers, T) mean gate of the patches covering each step
    burstiness: np.ndarray  # (T,) mean log(1 + patch burstiness) of the covering patches


@dataclass
class RoutingStats:
    """Summary of SAGE-TS routing over a set of windows."""

    transformer_share: list[float]  # per layer: fraction of patches with g > 0.5
    corr: list[float]               # per layer: Pearson corr(log1p(burstiness), g)
    gate_calm: float                # mean gate (last layer) on the calmest half of the patches
    gate_bursty: float              # mean gate (last layer) on the burstiest 10% of the patches
    n_patches: int
    patch_burst: np.ndarray         # (P,) log1p burstiness of every patch (for scatter plots)
    patch_gate: np.ndarray          # (P,) last-layer gate of every patch


# --------------------------------------------------------------------------- windows
def window_starts(T: int, L: int, H: int, stride: int) -> list[int]:
    """Rolling-origin window starts with a full lookback and a full horizon inside ``T`` rows."""
    if T < L + H:
        return []
    starts = list(range(0, T - L - H + 1, max(1, stride)))
    if starts[-1] != T - L - H:
        starts.append(T - L - H)
    return starts


def _windows(values: np.ndarray, starts: list[int], L: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """(W, L, 1) lookbacks and (W, H) targets of one channel."""
    x = np.stack([values[s : s + L] for s in starts])[..., None]
    y = np.stack([values[s + L : s + L + H] for s in starts])
    return x.astype(float), y.astype(float)


def seasonal_naive(x: np.ndarray, H: int, season: int = 24) -> np.ndarray:
    """Repeat the last ``season`` steps of each lookback over the horizon. x: (W, L) -> (W, H)."""
    last = x[:, -season:]
    reps = int(np.ceil(H / season))
    return np.tile(last, (1, reps))[:, :H]


# --------------------------------------------------------------------------- routing
def routing_timeline(sage: nn.Module, values: np.ndarray, L: int, patch_len: int, stride: int) -> RoutingTimeline:
    """Gates and burstiness per time step for one channel, using back-to-back lookback windows.

    The series is cut into consecutive windows of ``L`` rows (plus one final window ending at the
    last row). Each patch's gate is spread over the steps it covers and averaged where patches
    overlap.

    Args:
        sage: SAGE-TS model in eval mode.
        values: (T,) raw values of one channel.
        L: Lookback length.
        patch_len: Patch length of the model.
        stride: Patch stride of the model.

    Returns:
        :class:`RoutingTimeline`.
    """
    v = np.asarray(values, dtype=float)
    T = len(v)
    starts = list(range(0, T - L + 1, L))
    if starts and starts[-1] != T - L:
        starts.append(T - L)
    x = np.stack([v[s : s + L] for s in starts])[..., None]
    _, aux = sage_aux(sage, x)
    gates = aux["gates"][:, :, 0]               # (layers, W, N)
    burst = np.log1p(aux["burstiness"][:, 0])   # (W, N)
    n_layers, _, N = gates.shape
    g_sum = np.zeros((n_layers, T))
    b_sum = np.zeros(T)
    count = np.zeros(T)
    for w, s in enumerate(starts):
        for i in range(N):
            a, b = s + i * stride, min(s + i * stride + patch_len, s + L)
            g_sum[:, a:b] += gates[:, w, i : i + 1]
            b_sum[a:b] += burst[w, i]
            count[a:b] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return RoutingTimeline(gates=g_sum / count, burstiness=b_sum / count)


def routing_stats(sage: nn.Module, x: np.ndarray) -> RoutingStats:
    """Routing summary over lookback windows ``x`` of shape (W, L, C)."""
    _, aux = sage_aux(sage, x)
    g = aux["gates"]                              # (layers, W, C, N)
    b = np.log1p(aux["burstiness"]).ravel()       # (W*C*N,)
    last = g[-1].ravel()
    corr = []
    for layer in g:
        gl = layer.ravel()
        corr.append(float(np.corrcoef(b, gl)[0, 1]) if b.std() > 0 and gl.std() > 0 else float("nan"))
    calm = b <= np.median(b)
    bursty = b >= np.percentile(b, 90)
    return RoutingStats(
        transformer_share=[float((layer > 0.5).mean()) for layer in g], corr=corr,
        gate_calm=float(last[calm].mean()), gate_bursty=float(last[bursty].mean()),
        n_patches=int(last.size), patch_burst=b, patch_gate=last,
    )


# --------------------------------------------------------------------------- backtest
def count_params(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


@torch.no_grad()
def latency_ms(model: nn.Module, L: int, reps: int = 5) -> float:
    """Median CPU time of one single-channel forecast, in milliseconds."""
    x = np.zeros((1, L, 1), dtype=np.float32)
    forecast(model, x)  # warm-up
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        forecast(model, x)
        times.append(time.perf_counter() - t)
    return float(np.median(times) * 1000)


def wape(pred: np.ndarray, truth: np.ndarray) -> float:
    """Weighted absolute percentage error: sum|error| / sum|truth| (NaN if the truth is all zero)."""
    denom = np.abs(truth).sum()
    return float(np.abs(pred - truth).sum() / denom) if denom > 0 else float("nan")


def backtest(models: dict[str, nn.Module], values: np.ndarray, L: int, H: int, stride: int = 24,
             season: int = 24, bursty_quantile: float = 90.0) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Rolling-origin backtest of every model on one channel.

    Windows whose lookback is among the burstiest (max per-step Haar score above the
    ``bursty_quantile`` percentile of all windows) are scored separately as "bursty".

    Args:
        models: Label -> model (any model taking (B, L, C) and returning (B, H, C)).
        values: (T,) raw values of one channel.
        L: Lookback length.
        H: Horizon.
        stride: Steps between window starts.
        season: Season length of the naive reference (24 = repeat the last day of hourly data).
        bursty_quantile: Percentile that separates bursty lookbacks.

    Returns:
        (table with one row per model, label -> residuals truth - forecast of shape (W, H)).
        Empty table if the series is shorter than ``L + H``.
    """
    v = np.asarray(values, dtype=float)
    starts = window_starts(len(v), L, H, stride)
    cols = ["model", "WAPE", "WAPE calm", "WAPE bursty", "MAE", "ms / forecast", "params", "windows"]
    if not starts:
        return pd.DataFrame(columns=cols), {}
    x, y = _windows(v, starts, L, H)
    score = np.array([step_burstiness(w[:, 0]).max() for w in x])
    bursty = score >= np.percentile(score, bursty_quantile)
    preds = {name: forecast(m, x)[..., 0] for name, m in models.items()}
    preds[NAIVE_LABEL] = seasonal_naive(x[..., 0], H, season) if L >= season else np.repeat(x[:, -1:, 0], H, 1)
    rows = []
    for name, p in preds.items():
        m = models.get(name)
        rows.append({
            "model": name, "WAPE": wape(p, y),
            "WAPE calm": wape(p[~bursty], y[~bursty]) if (~bursty).any() else float("nan"),
            "WAPE bursty": wape(p[bursty], y[bursty]) if bursty.any() else float("nan"),
            "MAE": float(np.abs(p - y).mean()),
            "ms / forecast": latency_ms(m, L) if m is not None else float("nan"),
            "params": count_params(m) if m is not None else 0,
            "windows": len(starts),
        })
    return pd.DataFrame(rows, columns=cols), {k: y - p for k, p in preds.items()}


def prediction_band(point: np.ndarray, residuals: np.ndarray, lo: float = 10.0,
                    hi: float = 90.0) -> tuple[np.ndarray, np.ndarray]:
    """Empirical band: forecast plus the per-step residual percentiles of the backtest.

    Args:
        point: (H,) point forecast.
        residuals: (W, H) backtest residuals (truth - forecast) of the same model.
        lo: Lower percentile.
        hi: Upper percentile.

    Returns:
        (lower, upper), each (H,).
    """
    p = np.asarray(point, dtype=float)
    if residuals is None or len(residuals) == 0:
        return p.copy(), p.copy()
    return p + np.percentile(residuals, lo, axis=0), p + np.percentile(residuals, hi, axis=0)


def demand_breaches(values: np.ndarray, times: pd.DatetimeIndex | None, limit: float) -> pd.DataFrame:
    """Forecast steps above a demand limit (same units as the series)."""
    v = np.asarray(values, dtype=float)
    idx = np.flatnonzero(v > limit)
    when = times[idx] if times is not None else idx
    return pd.DataFrame({"when": when, "forecast": v[idx], "over_limit": v[idx] - limit})

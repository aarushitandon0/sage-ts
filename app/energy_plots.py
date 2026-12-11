"""Matplotlib figures for the energy dashboard (no Streamlit import)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sage.utils.analysis import patch_edges
from sage.utils.plotting import MODEL_COLORS, plt

# Light palette (the default) and dark palette, swapped by :func:`set_theme`.
PRIMARY = "#0F766E"
PRIMARY_SOFT = "#CCFBF1"
ALERT = "#D92D20"
WATCH = "#F79009"
INK = "#101828"
MUTED = "#667085"
GRID = "#EAECF0"
SURFACE = "#FFFFFF"
EDGE = "#D0D5DD"
BURST_CMAP = "Oranges"
GATE_CMAP = "BuGn"
DARK = False

DARK_MODEL_COLORS = {
    "mamba_only": "#60A5FA",
    "transformer_only": "#FB923C",
    "sage_length_based": "#34D399",
    "sage_wavelet_only": "#FBBF24",
    "sage_learned": "#F9A8D4",
    "sage_random": "#4ADE80",
    "dlinear": "#B6B6AE",
    "sage_wavelet_calibrated": "#C4B5FD",
    "sage_wavelet_prior": "#FDA4AF",
    "sage_learned_balanced": "#D6B87A",
}


def set_theme(dark: bool = False) -> None:
    """Switch the figure palette for a light or dark app background.

    Args:
        dark: True for the dark palette, False for the light palette.
    """
    global DARK, PRIMARY, PRIMARY_SOFT, ALERT, WATCH, INK, MUTED, GRID, SURFACE, EDGE, BURST_CMAP, GATE_CMAP
    DARK = bool(dark)
    if DARK:
        PRIMARY, PRIMARY_SOFT = "#2DD4BF", "#134E4A"
        ALERT, WATCH = "#F97066", "#FDB022"
        INK, MUTED = "#E6EDF3", "#98A9C2"
        GRID, SURFACE, EDGE = "#22324A", "#111C2E", "#33445F"
        BURST_CMAP, GATE_CMAP = "magma", "viridis"
    else:
        PRIMARY, PRIMARY_SOFT = "#0F766E", "#CCFBF1"
        ALERT, WATCH = "#D92D20", "#F79009"
        INK, MUTED = "#101828", "#667085"
        GRID, SURFACE, EDGE = "#EAECF0", "#FFFFFF", "#D0D5DD"
        BURST_CMAP, GATE_CMAP = "Oranges", "BuGn"
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": EDGE,
        "axes.labelcolor": MUTED,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    })


def _model_color(name: str) -> str:
    """Colour for a model name, brightened on the dark background."""
    if DARK:
        return DARK_MODEL_COLORS.get(name, MODEL_COLORS.get(name, "#9CA3AF"))
    return MODEL_COLORS.get(name, "#888888")


def _style(ax) -> None:
    """Apply the dashboard's recessive axes style."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.grid(False, axis="x")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(EDGE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_color(MUTED)


def _fig(w: float, h: float):
    fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    fig.patch.set_facecolor(SURFACE)
    return fig, ax


def _x_axis(df: pd.DataFrame) -> np.ndarray:
    """Date values if present, else row positions."""
    return pd.to_datetime(df["date"]).to_numpy() if "date" in df.columns else np.arange(len(df))


def plot_series_with_alerts(df: pd.DataFrame, channel: str, scores: np.ndarray, alarm: np.ndarray,
                            events: list[np.ndarray]) -> "plt.Figure":
    """Channel series with alarm events shaded and alarm steps marked."""
    fig, ax = _fig(12, 3.5)
    x = _x_axis(df)
    y = df[channel].to_numpy(dtype=float)
    ax.plot(x, y, color=PRIMARY, lw=1.5, label=channel, zorder=2)
    for i, g in enumerate(events):
        ax.axvspan(x[g[0]], x[g[-1]], color=ALERT, alpha=0.10 if DARK else 0.06, lw=0,
                   label="alarm event" if i == 0 else "_nolegend_")
    ax.scatter(x[alarm], y[alarm], color=ALERT, s=22, zorder=3, label="alarm step",
               edgecolors=SURFACE, linewidths=0.5)
    ax.set_ylabel(channel)
    ax.legend(loc="upper left", ncol=2, frameon=False)
    _style(ax)
    return fig


def plot_scores(scores: np.ndarray, threshold: float, alarm: np.ndarray, df: pd.DataFrame) -> "plt.Figure":
    """Burstiness score over time with the threshold line and alarm steps."""
    fig, ax = _fig(12, 2.7)
    x = _x_axis(df)
    ax.plot(x, scores, color=INK, lw=1.2, label="burstiness score")
    ax.fill_between(x, scores, color=PRIMARY, alpha=0.12 if DARK else 0.10, linewidth=0)
    ax.axhline(threshold, color=ALERT, ls="--", lw=1.2, label=f"threshold {threshold:.2f}")
    ax.scatter(x[alarm], scores[alarm], color=ALERT, s=20, zorder=3, edgecolors=SURFACE, linewidths=0.5)
    ax.set_ylabel("score")
    ax.legend(loc="upper right", ncol=2, frameon=False)
    _style(ax)
    return fig


def plot_forecast(res, channel: int, columns: list[str], names: list[str]) -> "plt.Figure":
    """Lookback, truth and forecasts for one channel, in raw units."""
    L = len(res.x)
    H = len(res.forecasts[names[0]])
    fig, ax = _fig(12, 3.7)
    ax.axvspan(L - 0.5, L + H - 0.5, color=PRIMARY, alpha=0.06 if DARK else 0.04, lw=0)
    ax.plot(np.arange(L), res.x[:, channel], color=PRIMARY, lw=1.5, label="input (lookback)")
    t = np.arange(L, L + H)
    if res.truth is not None:
        ax.plot(t, res.truth[:, channel], color=INK, lw=1.8, label="truth")
    for name in names:
        ax.plot(t, res.forecasts[name][:, channel], color=_model_color(name), lw=1.5, label=name)
    ax.axvline(L - 0.5, color=EDGE, lw=1)
    ax.set_xlabel("step from the window start")
    ax.set_ylabel(columns[channel])
    ax.legend(loc="upper left", ncol=3, frameon=False)
    _style(ax)
    return fig


def plot_window_diagnostics(res, channel: int, patch_len: int, stride: int) -> "plt.Figure":
    """Per-patch burstiness and per-layer gate strips aligned to the input window."""
    L = len(res.x)
    edges = patch_edges(L, patch_len, stride)
    n_layers = res.gates.shape[0]
    fig, axes = plt.subplots(1 + n_layers, 1, figsize=(12, 0.72 * (1 + n_layers) + 0.9),
                             sharex=True, constrained_layout=True)
    fig.patch.set_facecolor(SURFACE)
    axes = np.atleast_1d(axes)
    b = axes[0].pcolormesh(edges, [0, 1], np.log1p(res.burstiness[channel])[None],
                           cmap=BURST_CMAP, vmin=0)
    axes[0].set_ylabel("burstiness", rotation=0, ha="right", va="center", color=MUTED)
    last = None
    for i in range(n_layers):
        last = axes[1 + i].pcolormesh(edges, [0, 1], res.gates[i, channel][None],
                                      cmap=GATE_CMAP, vmin=0, vmax=1)
        axes[1 + i].set_ylabel(f"gate L{i + 1}", rotation=0, ha="right", va="center", color=MUTED)
    for ax in axes:
        ax.set_yticks([])
        ax.grid(False)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_xlim(0, L)
    axes[-1].set_xlabel("step in the input window (one cell per patch)")
    fig.colorbar(b, ax=axes[0], label="log(1+score)", pad=0.01)
    if last is not None:
        fig.colorbar(last, ax=axes[1:], label="g: 0 Mamba, 1 Transformer", pad=0.01)
    return fig


def plot_daily(report: pd.DataFrame, channel: str) -> "plt.Figure":
    """Daily (or weekly/monthly) totals as bars."""
    fig, ax = _fig(12, 3.1)
    ax.bar(report["date"], report["total"], color=PRIMARY, width=0.8, alpha=0.9)
    ax.set_ylabel(f"{channel} total")
    _style(ax)
    ax.tick_params(axis="x", rotation=30)
    return fig


def plot_profile(profile: pd.DataFrame, channel: str) -> "plt.Figure":
    """Mean value by hour of day, weekday against weekend."""
    fig, ax = _fig(12, 3.1)
    ax.plot(profile["hour"], profile["weekday"], marker="o", ms=4, color=PRIMARY, label="weekday")
    ax.plot(profile["hour"], profile["weekend"], marker="o", ms=4, color=WATCH, label="weekend")
    ax.set_xlabel("hour of day")
    ax.set_ylabel(channel)
    ax.set_xticks(range(0, 24, 2))
    ax.legend(frameon=False)
    _style(ax)
    return fig

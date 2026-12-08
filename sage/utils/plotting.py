"""Shared matplotlib style: fixed colours per entity so every figure reads the same."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
SHADE = "#eda100"  # spike-region shading (used at low alpha)

# Colour follows the model, never its rank in a given plot.
MODEL_COLORS = {
    "mamba_only": "#2a78d6",
    "transformer_only": "#eb6834",
    "sage_length_based": "#1baf7a",
    "sage_wavelet_only": "#eda100",
    "sage_learned": "#e87ba4",
    "sage_random": "#008300",
    "dlinear": "#7a7a72",
    "sage_wavelet_calibrated": "#8f5bd6",
    "sage_wavelet_prior": "#b8325a",
    "sage_learned_balanced": "#5a4a2f",
}
SERIES_BLUE = "#2a78d6"
ACCENT = "#e34948"


def apply_style() -> None:
    """Set recessive axes/grid defaults on the global matplotlib rcParams."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": "#c3c2b7",
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "lines.linewidth": 1.5,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def save(fig: "plt.Figure", path: str | Path) -> Path:
    """Save a figure (creating parent dirs) and close it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path

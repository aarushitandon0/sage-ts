"""Tests for the dashboard figure palette."""

import pandas as pd
import pytest

from app import energy_plots as ep


def _report() -> pd.DataFrame:
    """Minimal daily report frame for one figure."""
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=3, freq="D"),
        "total": [10.0, 12.0, 11.0],
        "mean": [2.0, 2.4, 2.2],
        "peak": [4.0, 5.0, 4.5],
    })


def test_plot_theme_switches_background() -> None:
    """Dark mode changes the figure surface and the light mode restores it."""
    try:
        ep.set_theme(True)
        assert ep.SURFACE == "#111C2E"
        fig = ep.plot_daily(_report(), "load")
        assert fig.get_facecolor()[:3] == pytest.approx((17 / 255, 28 / 255, 46 / 255))
    finally:
        ep.set_theme(False)
        ep.plt.close("all")
    assert ep.SURFACE == "#FFFFFF"
    fig = ep.plot_daily(_report(), "load")
    assert fig.get_facecolor()[:3] == pytest.approx((1.0, 1.0, 1.0))
    ep.plt.close(fig)

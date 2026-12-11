"""Tests for the dashboard hybrid-engine analytics (app/hybrid_core.py)."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from app import hybrid_core as hc
from sage.models.factory import build_model
from tests.helpers import TINY_MODEL_CFG

L, H = 32, 16


class _Last(nn.Module):
    """Toy forecaster: repeats the last lookback value (B, L, C) -> (B, H, C)."""

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x[:, -1:, :] * self.w).repeat(1, H, 1)


def _sage(router: str = "wavelet_only") -> nn.Module:
    return build_model("sage_ts", L, H, TINY_MODEL_CFG, router=router, seed=0).eval()


def _series(n: int = 200) -> np.ndarray:
    t = np.arange(n)
    v = 10 + 3 * np.sin(2 * np.pi * t / 24)
    v[int(0.6 * n)] += 25.0
    return v


def test_window_starts_cover_the_end() -> None:
    assert hc.window_starts(100, L, H, 24) == [0, 24, 48, 52]
    assert hc.window_starts(L + H - 1, L, H, 24) == []


def test_seasonal_naive_repeats_last_day() -> None:
    x = np.arange(48, dtype=float)[None]
    out = hc.seasonal_naive(x, 30, season=24)
    assert out.shape == (1, 30)
    assert np.allclose(out[0, :24], np.arange(24, 48)) and np.allclose(out[0, 24:], np.arange(24, 30))


def test_wape() -> None:
    assert hc.wape(np.array([1.0, 3.0]), np.array([2.0, 2.0])) == pytest.approx(0.5)
    assert np.isnan(hc.wape(np.zeros(2), np.zeros(2)))


def test_backtest_table_and_residuals() -> None:
    v = _series()
    table, resid = hc.backtest({"last": _Last(), "sage": _sage()}, v, L, H, stride=24, season=24)
    assert list(table["model"]) == ["last", "sage", hc.NAIVE_LABEL]
    assert (table["windows"] == len(hc.window_starts(len(v), L, H, 24))).all()
    assert table["WAPE"].notna().all() and (table["WAPE"] >= 0).all()
    assert resid["last"].shape == (table["windows"].iloc[0], H)
    assert table.loc[table["model"] == "sage", "params"].iloc[0] > 0


def test_backtest_never_sees_the_horizon() -> None:
    v = _series()
    t1, _ = hc.backtest({"last": _Last()}, v, L, H, stride=24)
    w = hc.window_starts(len(v), L, H, 24)
    v2 = v.copy()
    v2[w[0] + L : w[0] + L + H] += 100.0  # change only the first window's horizon
    _, r2 = hc.backtest({"last": _Last()}, v2, L, H, stride=24)
    _, r1 = hc.backtest({"last": _Last()}, v, L, H, stride=24)
    pred1 = v[w[0] + L : w[0] + L + H] - r1["last"][0]
    pred2 = v2[w[0] + L : w[0] + L + H] - r2["last"][0]
    assert np.allclose(pred1, pred2)
    assert t1["WAPE"].notna().all()


def test_backtest_short_series_is_empty() -> None:
    table, resid = hc.backtest({"last": _Last()}, np.ones(L + H - 1), L, H)
    assert table.empty and resid == {}


def test_routing_timeline_shapes_and_coverage() -> None:
    v = _series(100)
    tl = hc.routing_timeline(_sage(), v, L, TINY_MODEL_CFG["patch_len"], TINY_MODEL_CFG["stride"])
    assert tl.gates.shape == (TINY_MODEL_CFG["n_layers"], 100) and tl.burstiness.shape == (100,)
    g = tl.gates[~np.isnan(tl.gates)]
    assert g.size and (g >= 0).all() and (g <= 1).all()


def test_wavelet_router_gate_follows_burstiness() -> None:
    v = _series(300)
    x = np.stack([v[s : s + L] for s in range(0, len(v) - L + 1, 8)])[..., None]
    s = hc.routing_stats(_sage("wavelet_only"), x)
    assert s.corr[-1] > 0.9
    assert s.gate_bursty > s.gate_calm
    assert 0.0 <= s.transformer_share[-1] <= 1.0 and s.n_patches == s.patch_gate.size


def test_prediction_band_brackets_the_point() -> None:
    point = np.full(4, 10.0)
    resid = np.array([[-2.0, -1, 0, 1], [2.0, 1, 0, -1], [0.0, 0, 0, 0]])
    lo, hi = hc.prediction_band(point, resid)
    assert (lo <= point).all() and (hi >= point).all() and lo[0] < hi[0]
    lo2, hi2 = hc.prediction_band(point, None)
    assert np.allclose(lo2, point) and np.allclose(hi2, point)


def test_demand_breaches() -> None:
    times = pd.date_range("2024-01-01", periods=4, freq="h")
    br = hc.demand_breaches(np.array([1.0, 5.0, 2.0, 7.0]), times, 4.0)
    assert list(br["when"]) == [times[1], times[3]]
    assert br["over_limit"].tolist() == pytest.approx([1.0, 3.0])


def test_latency_and_params() -> None:
    m = _Last()
    assert hc.count_params(m) == 1
    assert hc.latency_ms(m, L, reps=2) >= 0.0


def test_demo_assets_load_the_burst_aware_variant() -> None:
    from app.demo_core import REPO_ROOT, load_assets

    if not (REPO_ROOT / "app" / "assets" / "sage_burst_aware" / "best.pt").exists():
        pytest.skip("burst-aware checkpoint not shipped")
    a = load_assets()
    assert "sage_wavelet_calibrated" in a.variants
    assert a.variants["sage_wavelet_calibrated"].router_type == "wavelet_calibrated"
    assert a.variant_meta["sage_wavelet_calibrated"]["L"] == a.L

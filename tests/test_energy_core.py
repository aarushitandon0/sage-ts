"""Tests for the energy dashboard backend (app/energy_core.py)."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import energy_core as ec
from app.demo_core import REPO_ROOT
from sage.models.factory import build_model
from tests.helpers import TINY_MODEL_CFG

COLS = ["load_a", "load_b"]


def _csv(n: int = 300, date: bool = True, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(10, 2, size=(n, 2)), columns=COLS)
    if date:
        df.insert(0, "date", pd.date_range("2024-01-01", periods=n, freq="h").astype(str))
    return df.to_csv(index=False).encode()


def _load(data: bytes | None = None, min_rows: int = 96) -> pd.DataFrame:
    return ec.load_energy_csv(io.BytesIO(data or _csv()), min_rows)


def test_load_with_date() -> None:
    df = _load()
    assert list(df.columns) == ["date"] + COLS
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df[COLS].to_numpy().dtype == float


def test_load_without_date_and_sorts_dates() -> None:
    assert list(_load(_csv(date=False)).columns) == COLS
    data = pd.DataFrame({"date": ["2024-01-02", "2024-01-01"], "load_a": [2.0, 1.0]})
    df = ec.load_energy_csv(io.BytesIO(data.to_csv(index=False).encode()), min_rows=1)
    assert df["load_a"].tolist() == [1.0, 2.0]


@pytest.mark.parametrize("bad, msg", [
    (b"", "no data rows|Could not read"),
    (b"date,load_a,load_b\n2024-01-01,1,2\n", "lookback of 96 rows"),
    (b"date,load_a\n2024-01-01,abc\n", "Non-numeric values in column 'load_a'"),
    (b"date,load_a\n2024-01-01,\n", "no numeric values"),
    (b"date,load_a\nnot-a-date,1\n", "not dates"),
])
def test_load_errors(bad: bytes, msg: str) -> None:
    with pytest.raises(ec.EnergyDataError, match=msg):
        ec.load_energy_csv(io.BytesIO(bad))


def test_period_and_labels() -> None:
    df = _load()
    p = ec.infer_period(df)
    assert p == pd.Timedelta(hours=1)
    assert ec.frequency_label(p) == "hourly"
    assert ec.frequency_label(pd.Timedelta(minutes=15)) == "sub-hourly"
    assert ec.frequency_label(pd.Timedelta(days=1)) == "daily"
    assert ec.frequency_label(None) == "unknown"
    assert ec.points_per_day(p) == 24 and ec.refractory_for(p) == 24


def test_consumption_stats_and_report() -> None:
    df = _load()
    s = ec.consumption_stats(df["load_a"].to_numpy())
    assert s["peak"] == pytest.approx(df["load_a"].max())
    assert s["load_factor"] == pytest.approx(s["mean"] / s["peak"])
    rep = ec.consumption_report(df, "load_a")
    assert {"date", "total", "mean", "peak"} <= set(rep.columns)
    prof = ec.demand_profile(df, "load_a")
    assert len(prof) == 24 and prof["hour"].tolist() == list(range(24))


def _week(n_days: int = 7, off_value: float = 1.0) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n_days * 24, freq="h")
    work = (idx.day_of_week < 5) & (idx.hour >= 8) & (idx.hour < 19)
    values = np.where(work, 10.0, off_value)
    return pd.DataFrame({"date": idx, "load_a": values})


def test_wastage_prefers_night_load() -> None:
    lean = ec.wastage_indicators(_week(off_value=1.0), "load_a")
    wasteful = ec.wastage_indicators(_week(off_value=9.0), "load_a")
    assert wasteful.score > lean.score
    assert wasteful.off_hours_ratio > lean.off_hours_ratio
    assert wasteful.level in {"low", "medium", "high"}
    assert wasteful.off_hours_excess >= lean.off_hours_excess >= 0.0


def test_off_hours_excess_flags_a_night_spike() -> None:
    df = _week(off_value=1.0)
    night = df["date"].dt.hour.isin([1, 2, 3])
    df.loc[night, "load_a"] = 8.0
    report = ec.wastage_indicators(df, "load_a")
    assert report.off_hours_excess > 0.0


def test_wastage_needs_dates() -> None:
    with pytest.raises(ec.EnergyDataError, match="date column"):
        ec.wastage_indicators(_load(_csv(date=False)), "load_a")


def test_wastage_rejects_signed_series() -> None:
    df = _week(off_value=1.0)
    df.loc[df.index[0], "load_a"] = -2.0
    report = ec.wastage_indicators(df, "load_a")
    assert report.level == "not available"
    assert report.score == 0 and np.isnan(report.off_hours_ratio)
    assert any("negative" in n for n in report.notes)


def test_summarize_channels_flags_the_spiky_asset() -> None:
    idx = pd.date_range("2024-01-01", periods=500, freq="h")
    calm = np.linspace(1.0, 2.0, 500)
    spiky = calm.copy()
    spiky[300] += 50.0
    df = pd.DataFrame({"date": idx, "calm": calm, "spiky": spiky})
    rows = ec.summarize_channels(df, L=96, thresholds={"calm": 1e6, "spiky": 0.5})
    by = {r.channel: r for r in rows}
    assert by["spiky"].alarms >= 1 and by["spiky"].status == "Alert"
    assert by["calm"].status in {"Normal", "Watch"}
    assert len(by["calm"].recent) == 48
    assert all(len(r.recent) > 0 for r in rows)


def test_detect_alerts_finds_spikes() -> None:
    idx = pd.date_range("2024-01-01", periods=500, freq="h")
    values = np.sin(np.arange(500) / 12.0)
    values[[200, 300, 400]] += 25.0
    df = pd.DataFrame({"date": idx, "load_a": values})
    res = ec.detect_alerts(values, L=96, refractory=24)
    assert res.scores.shape == (500,)
    assert (res.scores[:95] == 0).all() and not res.alarm[:95].any()
    assert np.isfinite(res.threshold) and res.threshold > 0
    assert res.n_events >= 1
    assert res.table["peak_score"].max() > res.threshold
    assert {"start", "end", "steps", "peak_score"} <= set(res.table.columns)
    table = ec.alert_report(df, res)
    assert {"from", "to"} <= set(table.columns) and len(table) == len(res.table)


def test_default_threshold_ignores_future() -> None:
    s = np.linspace(1, 5, 200)
    a = ec.default_threshold(s)
    s2 = s.copy()
    s2[150:] = 1000.0
    assert ec.default_threshold(s2) == pytest.approx(a)


def test_uci_converter(tmp_path) -> None:
    from scripts.prepare_uci_electricity import read_uci, select_clients, to_hourly, to_kwh

    path = tmp_path / "LD2011_2014.txt"
    path.write_text(";MT_001;MT_002\n2011-01-01 00:15:00;1,5;0,5\n2011-01-01 00:30:00;1,5;0,5\n"
                    "2011-01-01 00:45:00;1,5;0,5\n2011-01-01 01:00:00;1,5;0,5\n")
    df = read_uci(path)
    assert len(df) == 4 and list(df.columns) == ["MT_001", "MT_002"]
    # UCI values are kW per 15 minutes: four readings of 1.5 kW are 4 x 1.5 x 0.25 = 1.5 kWh in total.
    hourly = to_hourly(df)
    assert hourly["MT_001"].sum() == pytest.approx(1.5)
    assert to_kwh(df)["MT_002"].tolist() == pytest.approx([0.125] * 4)
    assert list(select_clients(df, "MT_002", None).columns) == ["MT_002"]
    assert list(select_clients(df, None, 1).columns) == ["MT_001"]


def test_run_window_shapes_and_no_horizon_leak() -> None:
    L, H = 96, 96
    model = build_model("sage_ts", L, H, TINY_MODEL_CFG, router="wavelet_only").eval()
    raw = np.random.default_rng(0).normal(size=(300, 2))
    res = ec.run_window(model, {}, raw, 10, L, H)
    assert res.x.shape == (L, 2) and res.truth.shape == (H, 2)
    assert list(res.forecasts) == ["sage_wavelet_only"]
    assert res.burstiness.shape[1] == 11 and res.gates.shape[1:] == (2, 11)
    raw2 = raw.copy()
    raw2[10 + L:] += 100.0
    res2 = ec.run_window(model, {}, raw2, 10, L, H)
    np.testing.assert_allclose(res.forecasts["sage_wavelet_only"], res2.forecasts["sage_wavelet_only"], atol=1e-5)
    np.testing.assert_allclose(res.burstiness, res2.burstiness, atol=1e-6)

    short = ec.run_window(model, {}, raw[: L + 10], 0, L, H)
    assert short.truth is None


DASHBOARD = Path(REPO_ROOT / "app" / "dashboard.py")
ASSETS = Path(REPO_ROOT / "app" / "assets" / "sage_ts" / "best.pt")
ELECTRICITY = Path(REPO_ROOT / "app" / "assets" / "electricity_sample.csv")


def test_electricity_sample_is_usable() -> None:
    if not ELECTRICITY.exists():
        pytest.skip("electricity sample not shipped")
    df = ec.load_energy_csv(ELECTRICITY, 96)
    assert len(df) == 960 and "client_000" in df.columns
    report = ec.wastage_indicators(df, "client_000")
    assert report.level in {"low", "medium", "high"}
    assert np.isfinite(report.off_hours_ratio) and np.isfinite(report.base_load_ratio)


@pytest.mark.skipif(not ASSETS.exists(), reason="export the demo assets first")
def test_dashboard_page_runs() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DASHBOARD), default_timeout=240).run()
    assert not at.exception and not at.error
    assert any("Energy Monitor" in m.value for m in at.markdown)
    assert any("Fleet overview" in s.value for s in at.subheader)
    assert any("learned-balanced gate is learned" in m.value for m in at.markdown)
    if ELECTRICITY.exists():
        at.radio[0].set_value("Sample electricity (kWh)").run()
        assert not at.exception and not at.error
        assert any("Electricity sample" in m.value for m in at.markdown)

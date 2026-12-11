"""Tests for the dashboard business layer (app/energy_value.py)."""

import numpy as np
import pandas as pd
import pytest

from app import energy_core as ec
from app import energy_value as ev


def _building(n_days: int = 14, night: float = 8.0, spike_at: int | None = None) -> pd.DataFrame:
    """Hourly kWh: 10 in working hours, ``night`` otherwise, optional spike at one row."""
    dates = pd.date_range("2024-01-01", periods=24 * n_days, freq="h")
    work = (dates.day_of_week < 5) & (dates.hour >= 8) & (dates.hour < 19)
    v = np.where(work, 10.0, night) + np.random.default_rng(0).normal(0, 0.1, len(dates))
    if spike_at is not None:
        v[spike_at] = 60.0
    return pd.DataFrame({"date": dates, "site": v})


def test_format_money_indian_notation() -> None:
    assert ev.format_money(950) == "₹950"
    assert ev.format_money(250_000) == "₹2.50 L"
    assert ev.format_money(31_000_000) == "₹3.10 Cr"
    assert ev.format_money(1500, "$") == "$1,500"
    assert ev.format_money(float("nan")) == "n/a"


def test_to_kwh_units() -> None:
    v = np.array([4.0, 8.0])
    q = pd.Timedelta(minutes=15)
    assert np.allclose(ev.to_kwh(v, q, ev.UNIT_KWH), v)
    assert np.allclose(ev.to_kwh(v, q, ev.UNIT_KW), [1.0, 2.0])
    with pytest.raises(ValueError):
        ev.to_kwh(v, q, "volts")


def test_cost_summary_and_monthly_projection() -> None:
    v = np.full(48, 10.0)  # two days at 10 kWh per hour
    s = ev.cost_summary(v, pd.Timedelta(hours=1), ev.Tariff(price_per_kwh=8.0, co2_kg_per_kwh=0.5))
    assert s.kwh == pytest.approx(480.0) and s.cost == pytest.approx(3840.0)
    assert s.co2_kg == pytest.approx(240.0) and s.days == pytest.approx(2.0)
    assert s.monthly_kwh == pytest.approx(7200.0) and s.monthly_cost == pytest.approx(57600.0)


def test_week_over_week() -> None:
    v = np.concatenate([np.full(168, 1.0), np.full(168, 2.0)])
    this, prev, pct = ev.week_over_week(v, pd.Timedelta(hours=1))
    assert this == pytest.approx(336.0) and prev == pytest.approx(168.0) and pct == pytest.approx(100.0)
    this, prev, pct = ev.week_over_week(np.ones(100), pd.Timedelta(hours=1))
    assert this == pytest.approx(100.0) and np.isnan(prev) and np.isnan(pct)


def test_money_ready_needs_dates_and_non_negative() -> None:
    df = _building(2)
    assert ev.money_ready(df, ["site"])
    assert not ev.money_ready(df.drop(columns="date"), ["site"])
    df.loc[3, "site"] = -1.0
    assert not ev.money_ready(df, ["site"])


def test_forecast_outlook_peak_time_and_clipping() -> None:
    f = np.array([1.0, -5.0, 7.0, 2.0])
    last = pd.Timestamp("2024-01-01 23:00")
    o = ev.forecast_outlook(f, last, pd.Timedelta(hours=1), ev.Tariff(price_per_kwh=2.0))
    assert o.kwh == pytest.approx(10.0) and o.cost == pytest.approx(20.0)
    assert o.peak_time == pd.Timestamp("2024-01-02 02:00") and o.peak_kwh == pytest.approx(7.0)
    assert o.hours == pytest.approx(4.0)


def test_insights_flag_night_load_with_saving() -> None:
    df = _building(night=9.5)  # the building barely switches off at night
    p = ec.infer_period(df)
    w = ec.wastage_indicators(df, "site", p)
    a = ec.detect_alerts(df["site"].to_numpy(), threshold=1e9, refractory=24)
    items = ev.build_insights(df, "site", a, w, p, ev.Tariff())
    titles = [i.title for i in items]
    assert "Night and weekend load is high" in titles
    assert ev.total_saving(items) > 0
    order = [ev.SEVERITY_ORDER[i.severity] for i in items]
    assert order == sorted(order)


def test_insights_describe_an_after_hours_surge() -> None:
    spike = 24 * 9 + 2  # Wednesday 02:00
    df = _building(night=1.0, spike_at=spike)
    p = ec.infer_period(df)
    a = ec.detect_alerts(df["site"].to_numpy(), refractory=24)
    assert any(spike in g for g in a.events)
    items = ev.build_insights(df, "site", a, None, p, ev.Tariff())
    surge = [i for i in items if i.title.startswith("Unusual surge")]
    assert surge and "after hours" in surge[0].title and surge[0].severity == "high"
    assert "02:00" in surge[0].detail and "HVAC" in surge[0].action


def test_quiet_site_says_no_issue() -> None:
    df = _building(night=1.0)
    p = ec.infer_period(df)
    w = ec.wastage_indicators(df, "site", p)
    a = ec.detect_alerts(df["site"].to_numpy(), threshold=1e9, refractory=24)
    items = ev.build_insights(df, "site", a, w, p, ev.Tariff())
    assert items[0].title == "No issue found"


def test_report_markdown_contains_key_figures() -> None:
    df = _building(night=9.5)
    p = ec.infer_period(df)
    w = ec.wastage_indicators(df, "site", p)
    a = ec.detect_alerts(df["site"].to_numpy(), threshold=1e9, refractory=24)
    t = ev.Tariff()
    s = ev.cost_summary(df["site"].to_numpy(), p, t)
    o = ev.forecast_outlook(np.full(96, 5.0), df["date"].iloc[-1], p, t)
    items = ev.build_insights(df, "site", a, w, p, t, outlook=o)
    md = ev.report_markdown("site", "test", s, items, t, o, "Jan 2024")
    assert md.startswith("# Energy report: site")
    assert ev.format_money(s.cost) in md and "Action items" in md and "Next 96 hours" in md


def test_dashboard_action_center_runs() -> None:
    from app.demo_core import REPO_ROOT

    if not (REPO_ROOT / "app" / "assets" / "sage_ts" / "best.pt").exists():
        pytest.skip("export the demo assets first")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app" / "dashboard.py"), default_timeout=300).run()
    assert not at.exception and not at.error
    assert any("What to do about" in s.value for s in at.subheader)
    assert any("Projected monthly bill" in m.label for m in at.metric)
    assert any("Inside SAGE-TS" in s.value for s in at.subheader)
    assert any("corr(burstiness, gate)" in m.label for m in at.metric)
    at.radio[2].set_value("Validation-selected (learned-balanced)").run()  # switch the SAGE-TS router
    assert not at.exception and not at.error
    at.radio[0].set_value("Sample ETTh1 (load proxy)").run()  # signed series: no money figures
    assert not at.exception and not at.error
    assert not any("What to do about" in s.value for s in at.subheader)


def test_dashboard_tab_query_parameter() -> None:
    from app.demo_core import REPO_ROOT

    if not (REPO_ROOT / "app" / "assets" / "sage_ts" / "best.pt").exists():
        pytest.skip("export the demo assets first")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app" / "dashboard.py"), default_timeout=300)
    at.query_params["tab"] = "trend"
    at.run()
    assert not at.exception and not at.error
    at.query_params["tab"] = "no-such-tab"  # unknown names fall back to the first tab
    at.run()
    assert not at.exception and not at.error

"""Business layer of the energy dashboard: cost, carbon, forecast outlook and action items.

Turns the technical outputs (alarm events, wastage ratios, a forecast) into what a facility
manager acts on: rupees, kg CO2 and a short list of plain-English actions with an estimated
monthly saving. No Streamlit import, so it is unit tested.

Every money figure depends on two user settings: the tariff (currency per kWh) and the meter
unit. Readings are either energy per reading (kWh) or average power (kW); power is converted to
energy with the sampling period. Savings are estimates under stated assumptions, not measured
savings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.energy_core import AlertResult, WastageReport, is_working_hours

UNIT_KWH = "kWh per reading"
UNIT_KW = "kW (average power)"
UNITS = (UNIT_KWH, UNIT_KW)
DAYS_PER_MONTH = 30.0
AVOIDABLE_OFF_HOURS_SHARE = 0.25   # assumed avoidable share of off-hours load above the base load
BASE_LOAD_CUT = 0.10               # assumed achievable cut of the always-on base load
SEVERITY_ORDER = {"high": 0, "medium": 1, "info": 2}


@dataclass
class Tariff:
    """Price and emission factor used for every money and carbon figure.

    The defaults are editable in the dashboard: about INR 8 per kWh for a commercial
    connection and 0.71 kg CO2 per kWh for the Indian grid average (CEA baseline database).
    """

    price_per_kwh: float = 8.0
    co2_kg_per_kwh: float = 0.71
    currency: str = "₹"


@dataclass
class CostSummary:
    """Energy, cost and carbon of one channel over the data period, plus a monthly projection."""

    kwh: float
    cost: float
    co2_kg: float
    days: float
    monthly_kwh: float
    monthly_cost: float


@dataclass
class Outlook:
    """Forecast of the next horizon in money terms."""

    hours: float
    kwh: float
    cost: float
    co2_kg: float
    peak_kwh: float
    peak_time: pd.Timestamp | None
    times: pd.DatetimeIndex | None
    raw: np.ndarray | None = None   # (H,) forecast in the units of the readings, clipped at 0


@dataclass
class Insight:
    """One action item for the facility manager."""

    severity: str              # "high", "medium" or "info"
    title: str
    detail: str
    action: str
    monthly_saving: float | None = None


# --------------------------------------------------------------------------- formatting
def format_money(x: float, currency: str = "₹") -> str:
    """Money in Indian notation for rupees (lakh / crore), plain thousands otherwise."""
    if not np.isfinite(x):
        return "n/a"
    sign = "-" if x < 0 else ""
    a = abs(x)
    if currency == "₹":
        if a >= 1e7:
            return f"{sign}₹{a / 1e7:.2f} Cr"
        if a >= 1e5:
            return f"{sign}₹{a / 1e5:.2f} L"
        return f"{sign}₹{a:,.0f}"
    if a >= 1e6:
        return f"{sign}{currency}{a / 1e6:.2f}M"
    return f"{sign}{currency}{a:,.0f}"


def format_energy(kwh: float) -> str:
    """kWh, MWh or GWh with a sensible number of digits."""
    if not np.isfinite(kwh):
        return "n/a"
    if abs(kwh) >= 1e6:
        return f"{kwh / 1e6:.2f} GWh"
    if abs(kwh) >= 1e3:
        return f"{kwh / 1e3:.1f} MWh"
    return f"{kwh:,.0f} kWh"


def format_co2(kg: float) -> str:
    """kg or tonnes of CO2."""
    if not np.isfinite(kg):
        return "n/a"
    return f"{kg / 1e3:,.1f} t CO₂" if abs(kg) >= 1e3 else f"{kg:,.0f} kg CO₂"


# --------------------------------------------------------------------------- energy and cost
def hours_per_step(period: pd.Timedelta | None) -> float:
    """Length of one reading in hours (1 hour when the period is unknown)."""
    return 1.0 if period is None else period.total_seconds() / 3600.0


def to_kwh(values: np.ndarray, period: pd.Timedelta | None, unit: str = UNIT_KWH) -> np.ndarray:
    """Energy per reading in kWh.

    Args:
        values: Raw meter readings.
        period: Sampling period.
        unit: :data:`UNIT_KWH` (already energy) or :data:`UNIT_KW` (average power).

    Returns:
        kWh per reading, same shape as ``values``.

    Raises:
        ValueError: For an unknown unit.
    """
    v = np.asarray(values, dtype=float)
    if unit == UNIT_KWH:
        return v
    if unit == UNIT_KW:
        return v * hours_per_step(period)
    raise ValueError(f"unknown unit {unit!r}; use one of {UNITS}")


def money_ready(df: pd.DataFrame, channels: list[str]) -> bool:
    """True if cost figures make sense: dated, non-negative consumption series."""
    if "date" not in df.columns or not channels:
        return False
    return bool((df[channels].to_numpy(dtype=float) >= 0).all())


def cost_summary(values: np.ndarray, period: pd.Timedelta | None, tariff: Tariff,
                 unit: str = UNIT_KWH) -> CostSummary:
    """Total energy, cost and CO2 over the series, and a 30-day projection of the same rate."""
    kwh = to_kwh(values, period, unit)
    total = float(kwh.sum())
    days = len(kwh) * hours_per_step(period) / 24.0
    monthly = total / days * DAYS_PER_MONTH if days > 0 else float("nan")
    return CostSummary(
        kwh=total, cost=total * tariff.price_per_kwh, co2_kg=total * tariff.co2_kg_per_kwh, days=days,
        monthly_kwh=monthly, monthly_cost=monthly * tariff.price_per_kwh,
    )


def forecast_outlook(forecast_values: np.ndarray, last_date: pd.Timestamp | None,
                     period: pd.Timedelta | None, tariff: Tariff, unit: str = UNIT_KWH) -> Outlook:
    """Expected energy, cost, CO2 and peak time over the forecast horizon.

    Negative forecast values are clipped to zero (consumption cannot be negative).

    Args:
        forecast_values: (H,) forecast in raw units, starting the step after ``last_date``.
        last_date: Timestamp of the last observed reading, or None without dates.
        period: Sampling period.
        tariff: Price and emission factor.
        unit: Meter unit.
    """
    f = np.clip(np.asarray(forecast_values, dtype=float), 0.0, None)
    kwh = to_kwh(f, period, unit)
    total = float(kwh.sum())
    i = int(np.argmax(kwh)) if len(kwh) else 0
    times = None
    if last_date is not None and period is not None:
        times = pd.date_range(pd.Timestamp(last_date) + period, periods=len(f), freq=period)
    return Outlook(
        hours=len(f) * hours_per_step(period), kwh=total, cost=total * tariff.price_per_kwh,
        co2_kg=total * tariff.co2_kg_per_kwh, peak_kwh=float(kwh[i]) if len(kwh) else float("nan"),
        peak_time=times[i] if times is not None else None, times=times, raw=f,
    )


def week_over_week(values: np.ndarray, period: pd.Timedelta | None,
                   unit: str = UNIT_KWH) -> tuple[float, float, float]:
    """Energy of the last 7 days, of the 7 days before, and the change in percent.

    Returns NaN for the previous week and the change when the series is shorter than two weeks.
    """
    kwh = to_kwh(values, period, unit)
    n = max(1, int(round(7 * 24 / hours_per_step(period))))
    this = float(kwh[-n:].sum())
    if len(kwh) < 2 * n:
        return this, float("nan"), float("nan")
    prev = float(kwh[-2 * n : -n].sum())
    return this, prev, (100.0 * (this - prev) / prev) if prev > 0 else float("nan")


# --------------------------------------------------------------------------- insights
def typical_profile(df: pd.DataFrame, channel: str) -> np.ndarray:
    """Typical value at each step: the median of the series at the same hour and day type.

    Day type is weekday or weekend. Used to say "N times the usual load" in plain words; it is
    a descriptive baseline for reporting, not part of the causal alarm.
    """
    ts = pd.to_datetime(df["date"]).reset_index(drop=True)
    v = pd.Series(df[channel].to_numpy(dtype=float))
    key = ts.dt.hour.astype(str) + "_" + (ts.dt.day_of_week >= 5).astype(str)
    return v.groupby(key.to_numpy()).transform("median").to_numpy(dtype=float)


def _event_insight(df: pd.DataFrame, channel: str, event: np.ndarray, typical: np.ndarray,
                   period: pd.Timedelta | None, tariff: Tariff, unit: str) -> Insight:
    """Describe one alarm event against the usual load at that hour."""
    v = df[channel].to_numpy(dtype=float)
    ts = pd.to_datetime(df["date"]).reset_index(drop=True)
    seg = np.arange(event[0], event[-1] + 1)
    dev = np.abs(v[seg] - typical[seg])
    j = int(seg[int(np.argmax(dev))])
    when = ts.iloc[j]
    usual = typical[j]
    ratio = v[j] / usual if usual > 0 else float("inf")
    off_hours = not bool(is_working_hours(df.iloc[[j]])[0])
    excess = to_kwh(np.clip(v[seg] - typical[seg], 0.0, None), period, unit).sum()
    cost = float(excess * tariff.price_per_kwh)
    day = "weekend" if when.day_of_week >= 5 else when.strftime("%A")
    if 0.85 <= ratio <= 1.15:
        k = int(event[0])
        return Insight(
            "info", f"Sudden change in load on {ts.iloc[k]:%d %b}",
            f"The load changed sharply around {ts.iloc[k]:%d %b %H:%M}, but its level stayed close to the usual "
            f"for that hour (within 15%).",
            "Usually a schedule change or a large machine switching; confirm it was planned.",
        )
    if ratio > 1.0:
        size = f"{ratio:.1f}× the usual" if np.isfinite(ratio) else "far above the usual"
        detail = (f"{v[j]:,.0f} at {when:%d %b %H:%M}, {size} for a {day} at that hour "
                  f"(usual {usual:,.0f}). Extra energy in this event: {format_energy(excess)} "
                  f"(≈ {format_money(cost, tariff.currency)}).")
        action = ("Outside working hours: check for HVAC, lighting or machines left running."
                  if off_hours else "Check for a fault, a stuck load or an unscheduled heavy user.")
        title = f"Unusual surge on {when:%d %b}" + (" (after hours)" if off_hours else "")
        severity = "high" if ratio >= 1.5 or (off_hours and ratio >= 1.3) else "medium"
    else:
        detail = (f"{v[j]:,.0f} at {when:%d %b %H:%M}, only {ratio:.0%} of the usual for a {day} "
                  f"at that hour (usual {usual:,.0f}).")
        action = "Sudden drop: check for a tripped feeder, an outage or a meter fault."
        title = f"Unusual drop on {when:%d %b}"
        severity = "medium"
    # A one-off event cost is reported in the text, not as a recurring monthly saving.
    return Insight(severity, title, detail, action)


def build_insights(
    df: pd.DataFrame, channel: str, alerts: AlertResult, wastage: WastageReport | None,
    period: pd.Timedelta | None, tariff: Tariff, unit: str = UNIT_KWH,
    outlook: Outlook | None = None, max_events: int = 3,
) -> list[Insight]:
    """Plain-English action items for one asset, most urgent first.

    Sources: the largest alarm events (compared with the usual load at the same hour), the
    off-hours and base-load wastage indicators (converted to an estimated monthly saving under
    the assumptions :data:`AVOIDABLE_OFF_HOURS_SHARE` and :data:`BASE_LOAD_CUT`), the peak
    ratio, and the forecast outlook.

    Args:
        df: Frame from :func:`app.energy_core.load_energy_csv` (needs ``date``).
        channel: Asset column.
        alerts: Alarm result for the asset.
        wastage: Wastage report, or None.
        period: Sampling period.
        tariff: Price and emission factor.
        unit: Meter unit.
        outlook: Optional forecast outlook.
        max_events: Number of alarm events turned into items.

    Returns:
        Insights sorted by severity (high, medium, info).
    """
    items: list[Insight] = []
    days = len(df) * hours_per_step(period) / 24.0
    per_month = DAYS_PER_MONTH / days if days > 0 else 0.0

    if alerts.events and "date" in df.columns:
        typical = typical_profile(df, channel)
        scores = alerts.scores
        top = sorted(alerts.events, key=lambda g: -float(scores[g].max()))[:max_events]
        for g in sorted(top, key=lambda g: int(g[0])):
            items.append(_event_insight(df, channel, g, typical, period, tariff, unit))
        if len(alerts.events) > max_events:
            items.append(Insight("info", f"{len(alerts.events) - max_events} more alarm events",
                                 "Smaller events are listed in the Alerts tab.", "Review them weekly."))

    if wastage is not None and wastage.level not in ("not available",):
        excess_kwh = float(to_kwh(np.array([wastage.off_hours_excess]), period, unit)[0])
        monthly_off = excess_kwh * per_month
        saving = monthly_off * AVOIDABLE_OFF_HOURS_SHARE * tariff.price_per_kwh
        if np.isfinite(wastage.off_hours_ratio) and wastage.off_hours_ratio >= 0.6:
            items.append(Insight(
                "high" if wastage.off_hours_ratio >= 0.85 else "medium",
                "Night and weekend load is high",
                f"Outside working hours the site still draws {wastage.off_hours_ratio:.0%} of its working-hours "
                f"load: about {format_energy(monthly_off)} per month above the base load.",
                "Unless the site runs 24/7 (hospital, plant, data room), add an after-hours shutdown routine and "
                "timers for HVAC, lighting and non-critical machines. "
                f"Saving if {AVOIDABLE_OFF_HOURS_SHARE:.0%} of it is avoidable:",
                saving,
            ))
        v = df[channel].to_numpy(dtype=float)
        base_kwh = float(to_kwh(np.array([np.percentile(v, 5)]), period, unit)[0])
        if np.isfinite(wastage.base_load_ratio) and wastage.base_load_ratio >= 0.45:
            steps_per_month = DAYS_PER_MONTH * 24.0 / hours_per_step(period)
            cut = base_kwh * steps_per_month * BASE_LOAD_CUT * tariff.price_per_kwh
            items.append(Insight(
                "medium",
                "Always-on base load is large",
                f"The lowest load (5th percentile) is {wastage.base_load_ratio:.0%} of the average, so much of "
                "the bill is equipment that never switches off.",
                "Audit always-on loads (servers, chillers, pumps, standby). "
                f"Saving if the base load drops by {BASE_LOAD_CUT:.0%}:",
                cut,
            ))
        # A day-only office already has peak/mean of about 2.5, so only flag clearly sharper peaks.
        if np.isfinite(wastage.peak_to_mean) and wastage.peak_to_mean >= 3.0:
            items.append(Insight(
                "medium",
                "Sharp demand peaks",
                f"Peaks reach {wastage.peak_to_mean:.1f}× the average load. Commercial tariffs charge for the "
                "contracted maximum demand, so short peaks raise the fixed part of the bill.",
                "Stagger the start-up of large loads and avoid running them together.",
            ))

    if outlook is not None and np.isfinite(outlook.kwh):
        peak = f" Highest demand expected {outlook.peak_time:%a %d %b, %H:%M}." if outlook.peak_time is not None else ""
        items.append(Insight(
            "info",
            f"Next {outlook.hours:.0f} hours: about {format_money(outlook.cost, tariff.currency)}",
            f"Forecast {format_energy(outlook.kwh)} and {format_co2(outlook.co2_kg)}.{peak}",
            "Schedule flexible loads (pumps, EV charging, laundry, batch jobs) away from the peak hours.",
        ))

    if not any(i.severity in ("high", "medium") for i in items):
        items.insert(0, Insight("info", "No issue found", "No alarm event and no wastage indicator above its "
                                "trigger for this asset.", "Keep monitoring."))
    return sorted(items, key=lambda i: SEVERITY_ORDER[i.severity])


def total_saving(insights: list[Insight]) -> float:
    """Sum of the estimated monthly savings of the insights that have one."""
    return float(sum(i.monthly_saving for i in insights if i.monthly_saving))


# --------------------------------------------------------------------------- report
def report_markdown(asset: str, source: str, summary: CostSummary, insights: list[Insight],
                    tariff: Tariff, outlook: Outlook | None = None,
                    period_text: str = "") -> str:
    """A one-page energy report (Markdown) to hand to a facility or finance manager."""
    cur = tariff.currency
    lines = [
        f"# Energy report: {asset}",
        "",
        f"Source: {source}{(' · ' + period_text) if period_text else ''}",
        f"Tariff {cur}{tariff.price_per_kwh:g}/kWh · grid factor {tariff.co2_kg_per_kwh:g} kg CO₂/kWh",
        "",
        "## Summary",
        "",
        "| | Value |",
        "|---|---|",
        f"| Energy used | {format_energy(summary.kwh)} over {summary.days:.0f} days |",
        f"| Cost | {format_money(summary.cost, cur)} |",
        f"| Carbon | {format_co2(summary.co2_kg)} |",
        f"| Projected monthly bill | {format_money(summary.monthly_cost, cur)} |",
        f"| Estimated avoidable cost per month | {format_money(total_saving(insights), cur)} |",
    ]
    if outlook is not None:
        peak = f", peak {outlook.peak_time:%a %d %b %H:%M}" if outlook.peak_time is not None else ""
        lines.append(f"| Forecast, next {outlook.hours:.0f} h | {format_energy(outlook.kwh)}, "
                     f"{format_money(outlook.cost, cur)}{peak} |")
    lines += ["", "## Action items", ""]
    for n, i in enumerate(insights, 1):
        save = f" **{format_money(i.monthly_saving, cur)}/month.**" if i.monthly_saving else ""
        lines += [f"{n}. **[{i.severity.upper()}] {i.title}.** {i.detail}", f"   - Action: {i.action}{save}"]
    lines += [
        "",
        "## Notes",
        "",
        "- Alarms come from a causal wavelet burstiness score (no labels, no look-ahead). On the NAB "
        "labelled benchmark it had the best event F1 and about 30% fewer false alarms than a rolling z-score.",
        "- Savings are estimates under the stated assumptions, not measured savings.",
        "- The forecast model was trained on ETTh1 (transformer load data) and is applied here without retraining.",
    ]
    return "\n".join(lines) + "\n"

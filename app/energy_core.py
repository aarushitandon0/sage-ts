"""Backend logic for the energy monitoring dashboard (no Streamlit import, unit tested).

The dashboard has four jobs:

1. read a meter CSV (date column optional, any number of numeric channels),
2. forecast a lookback window with the trained SAGE-TS model and its baselines,
3. scan a channel with the causal wavelet burstiness score and group alarm steps into events,
4. build consumption and wastage summaries from the same series.

The model is channel independent and uses RevIN internally, so it accepts any number of
channels and any unit. Forecasts and reports are returned in the raw units of the input.

All scores are causal: a score at step ``t`` uses only steps ``<= t``. The alert threshold is
calibrated on a leading calibration period (15% of the series by default), and that period is
not scored, the same rule as the NAB benchmark in ``sage/utils/anomaly.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd
import torch
from torch import nn

from sage.utils.analysis import forecast, sage_aux
from sage.utils.anomaly import group_alarms, online_scores

DATE_NAMES = ("date", "datetime", "timestamp", "time", "ds")
DEFAULT_L = 96
DEFAULT_CALIBRATION = 0.15
DEFAULT_QUANTILE = 99.0


class EnergyDataError(ValueError):
    """The uploaded data cannot be used; the message is shown to the user as is."""


@dataclass
class AlertResult:
    """Causal burstiness scores, the alarm mask and the grouped alarm events of one channel."""

    scores: np.ndarray          # (T,) per-step burstiness, first L-1 steps are 0
    alarm: np.ndarray           # (T,) bool
    events: list[np.ndarray]    # each event: indices of its alarm steps
    threshold: float
    table: pd.DataFrame         # one row per event: start, end, steps, peak

    @property
    def n_events(self) -> int:
        """Number of alarm events."""
        return len(self.events)


@dataclass
class WindowResult:
    """One forecast window: input, optional truth, forecasts and routing diagnostics (raw units)."""

    x: np.ndarray                     # (L, C)
    truth: np.ndarray | None          # (H, C)
    forecasts: dict[str, np.ndarray]  # label -> (H, C)
    burstiness: np.ndarray            # (C, N) per patch
    gates: np.ndarray                 # (layers, C, N)


@dataclass
class ChannelSummary:
    """One row of the dashboard fleet table for a single channel."""

    channel: str
    mean: float
    peak: float
    load_factor: float
    alarms: int
    alarm_steps: int
    wastage_score: int | None
    wastage_level: str
    status: str
    recent: list[float]
    last_alarm_step: int | None = None   # row index where the most recent alarm event ends


@dataclass
class WastageReport:
    """Heuristic energy-wastage indicators for one channel.

    The indicators assume a building-like weekly schedule: working hours are Monday to Friday
    08:00-19:00. They are descriptive, not a validated savings estimate.
    """

    score: int
    level: str
    off_hours_ratio: float
    base_load_ratio: float
    peak_to_mean: float
    off_hours_excess: float
    components: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- ingestion
def _date_column(df: pd.DataFrame) -> str | None:
    """Name of the date column (by known name, else a parseable object first column)."""
    for c in df.columns:
        if str(c).strip().lower() in DATE_NAMES:
            return c
    first = df.columns[0]
    if df[first].dtype == object:
        probe = pd.to_datetime(df[first], errors="coerce")
        if probe.notna().mean() > 0.9:
            return first
    return None


def load_energy_csv(source: str | Path | IO, min_rows: int = DEFAULT_L) -> pd.DataFrame:
    """Read and validate a meter CSV: an optional date column plus numeric channels.

    The header may be ``date, col1, col2, ...`` or only numeric columns. Columns are kept in
    file order. Dates are parsed, sorted and kept as a ``date`` column.

    Args:
        source: Path or file-like object with CSV content.
        min_rows: Minimum number of rows (the model lookback).

    Returns:
        DataFrame with an optional ``date`` column first and float channel columns.

    Raises:
        EnergyDataError: With a user-readable message for unreadable, empty, non-numeric,
            non-finite or too-short data.
    """
    try:
        df = pd.read_csv(source)
    except Exception as e:  # unreadable / not a CSV
        raise EnergyDataError(f"Could not read the file as CSV ({type(e).__name__}: {e}).") from e
    if df.empty:
        raise EnergyDataError("The CSV has no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    date_col = _date_column(df)
    channels = [c for c in df.columns if c != date_col]
    if not channels:
        raise EnergyDataError("The CSV has no numeric channel columns.")

    out = pd.DataFrame(index=df.index)
    if date_col is not None:
        dates = pd.to_datetime(df[date_col], errors="coerce")
        if dates.isna().any():
            raise EnergyDataError(f"The date column '{date_col}' has values that are not dates.")
        out["date"] = dates.to_numpy()
        order = np.argsort(out["date"].to_numpy())
        out = out.iloc[order]
        df = df.iloc[order]

    numeric = {}
    for c in channels:
        vals = pd.to_numeric(df[c], errors="coerce")
        bad = df[c].notna() & vals.isna()
        if bad.any():
            raise EnergyDataError(f"Non-numeric values in column '{c}'.")
        if vals.isna().all():
            raise EnergyDataError(f"Column '{c}' has no numeric values.")
        numeric[c] = vals.to_numpy(dtype=float)
    for c, vals in numeric.items():
        out[c] = vals
    if not np.isfinite(out[channels].to_numpy()).all():
        raise EnergyDataError("The channel columns contain empty or non-finite values (NaN/inf).")
    if len(out) < min_rows:
        raise EnergyDataError(f"The CSV has {len(out)} rows but the model needs a lookback of {min_rows} rows.")
    return out.reset_index(drop=True)


def infer_period(df: pd.DataFrame) -> pd.Timedelta | None:
    """Median spacing of the ``date`` column, or None without dates."""
    if "date" not in df.columns or len(df) < 3:
        return None
    d = pd.to_datetime(df["date"]).diff().dropna()
    d = d[d > pd.Timedelta(0)]
    return d.median() if len(d) else None


def frequency_label(period: pd.Timedelta | None) -> str:
    """Short human label for a sampling period."""
    if period is None:
        return "unknown"
    hours = period.total_seconds() / 3600.0
    if hours <= 0.5:
        return "sub-hourly"
    if hours <= 1.5:
        return "hourly"
    if hours <= 30:
        return "daily"
    if hours <= 24 * 8:
        return "weekly"
    return "irregular"


def points_per_day(period: pd.Timedelta | None) -> int:
    """Number of samples in one day (used for reporting buckets and alarm merging)."""
    if period is None:
        return 24
    return max(1, int(round(24 * 3600 / period.total_seconds())))


def refractory_for(period: pd.Timedelta | None) -> int:
    """Steps during which new alarm crossings join the same event (one day by default)."""
    return points_per_day(period)


# --------------------------------------------------------------------------- forecasting
@torch.no_grad()
def run_window(
    sage: nn.Module, baselines: dict[str, nn.Module], raw: np.ndarray, start: int, L: int, H: int,
) -> WindowResult:
    """Forecast the window ``raw[start : start+L]`` and return routing diagnostics.

    Only the lookback window reaches the models. Rows after it are used for the optional truth
    only, so no horizon value can change the forecast or the burstiness score.

    Args:
        sage: A trained SAGE-TS model in eval mode.
        baselines: Label -> model (``mamba_only``, ``transformer_only``).
        raw: (T, C) raw-unit data.
        start: First row of the lookback.
        L: Lookback length of the checkpoint.
        H: Horizon of the checkpoint.

    Returns:
        :class:`WindowResult`.
    """
    x = np.asarray(raw[start : start + L], dtype=float)
    y, aux = sage_aux(sage, x[None])
    forecasts = {f"sage_{getattr(sage, 'router_type', 'ts')}": y[0]}
    for name, model in baselines.items():
        forecasts[name] = forecast(model, x[None])[0]
    truth = np.asarray(raw[start + L : start + L + H], dtype=float)
    return WindowResult(
        x=x,
        truth=truth if len(truth) == H else None,
        forecasts=forecasts,
        burstiness=aux["burstiness"][0],
        gates=aux["gates"][:, 0],
    )


# --------------------------------------------------------------------------- alerts
def default_threshold(scores: np.ndarray, calibration: float = DEFAULT_CALIBRATION,
                      quantile: float = DEFAULT_QUANTILE, min_steps: int = 0) -> float:
    """Percentile of the leading calibration scores (label free, never looks ahead).

    ``min_steps`` extends the calibration period so that it contains at least this many steps;
    the detector passes ``2 * L`` because the first ``L - 1`` steps have no score yet.
    """
    n = max(1, int(len(scores) * calibration), min(min_steps, len(scores)))
    calib = scores[:n]
    calib = calib[calib > 0]
    if not len(calib):
        calib = scores[scores > 0]
    return float(np.percentile(calib, quantile)) if len(calib) else float("nan")


def detect_alerts(
    values: np.ndarray, L: int = DEFAULT_L, threshold: float | None = None,
    calibration: float = DEFAULT_CALIBRATION, refractory: int = 24,
    scores: np.ndarray | None = None,
) -> AlertResult:
    """Causal wavelet alarm on one channel: scores, alarm mask and grouped events.

    Args:
        values: (T,) raw series values.
        L: Trailing window length.
        threshold: Alarm threshold; calibrated on the leading period if None.
        calibration: Fraction of the series used only for the default threshold.
        refractory: Steps after a crossing that belong to the same event.
        scores: Optional precomputed scores (saves work when scanning many channels).

    Returns:
        :class:`AlertResult`.
    """
    vals = np.asarray(values, dtype=float)
    if len(vals) < L:
        raise EnergyDataError(f"The series has {len(vals)} rows but the detector needs L={L}.")
    scores = online_scores(vals, L=L, detector="wavelet") if scores is None else np.asarray(scores, dtype=float)
    thr = default_threshold(scores, calibration, min_steps=2 * L) if threshold is None else float(threshold)
    alarm = scores > thr
    alarm[: L - 1] = False
    events = group_alarms(alarm, refractory)
    rows = [
        {"start": int(g[0]), "end": int(g[-1]), "steps": int(len(g)), "peak_score": float(scores[g].max())}
        for g in events
    ]
    return AlertResult(scores, alarm, events, thr, pd.DataFrame(rows, columns=["start", "end", "steps", "peak_score"]))


def summarize_channels(
    df: pd.DataFrame, L: int = DEFAULT_L, thresholds: dict[str, float] | None = None,
    period: pd.Timedelta | None = None, channels: list[str] | None = None,
    recent_steps: int = 48, max_channels: int = 24,
) -> list[ChannelSummary]:
    """Summarise each channel for the fleet table (stats, alarms, wastage, status).

    The alarm count uses each channel's own threshold: the value in ``thresholds`` when given,
    else the 99th percentile of that channel's leading calibration period. Status rules:
    ``Alert`` if there is at least one alarm event, else ``Watch`` if wastage is medium or high,
    else ``Normal``.

    Args:
        df: Frame from :func:`load_energy_csv`.
        L: Trailing window length.
        thresholds: Optional channel -> threshold map (for example the exported ETTh1 thresholds).
        period: Sampling period; inferred from the dates if None.
        channels: Channels to summarise, in order; defaults to all.
        recent_steps: Number of recent raw values kept for the table sparkline.
        max_channels: Upper bound on the number of channels scanned.

    Returns:
        One :class:`ChannelSummary` per channel.
    """
    names = [c for c in (channels or [c for c in df.columns if c != "date"]) if c in df.columns][:max_channels]
    p = period if period is not None else infer_period(df)
    refr = refractory_for(p)
    rows: list[ChannelSummary] = []
    for ch in names:
        v = df[ch].to_numpy(dtype=float)
        scores = online_scores(v, L=L, detector="wavelet")
        thr = thresholds.get(ch) if thresholds else None
        if thr is None or not np.isfinite(thr):
            thr = default_threshold(scores, min_steps=2 * L)
        alerts = detect_alerts(v, L=L, threshold=thr, refractory=refr, scores=scores)
        stats = consumption_stats(v)
        try:
            waste = wastage_indicators(df, ch, p)
        except EnergyDataError:
            waste = None
        level = waste.level if waste else "n/a"
        status = "Alert" if alerts.n_events else ("Watch" if level in ("medium", "high") else "Normal")
        rows.append(ChannelSummary(
            channel=ch, mean=stats["mean"], peak=stats["peak"], load_factor=stats["load_factor"],
            alarms=alerts.n_events, alarm_steps=int(alerts.alarm.sum()),
            wastage_score=waste.score if waste and waste.level != "not available" else None,
            wastage_level=level, status=status, recent=[float(x) for x in v[-recent_steps:]],
            last_alarm_step=int(alerts.events[-1][-1]) if alerts.events else None,
        ))
    return rows


def alert_report(df: pd.DataFrame, result: AlertResult) -> pd.DataFrame:
    """Add date/time columns to an alert table when the frame has dates."""
    table = result.table.copy()
    if table.empty:
        return table
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"]).reset_index(drop=True)
        table.insert(0, "from", dates.iloc[table["start"].to_numpy()].to_numpy())
        table.insert(1, "to", dates.iloc[table["end"].to_numpy()].to_numpy())
    return table


# --------------------------------------------------------------------------- consumption
def consumption_stats(values: np.ndarray) -> dict[str, float]:
    """Total, mean, peak, base load (5th percentile) and load factor of one channel."""
    v = np.asarray(values, dtype=float)
    peak = float(v.max())
    mean = float(v.mean())
    return {
        "total": float(v.sum()),
        "mean": mean,
        "peak": peak,
        "base": float(np.percentile(v, 5)),
        "load_factor": mean / peak if peak > 0 else float("nan"),
    }


def demand_profile(df: pd.DataFrame, channel: str) -> pd.DataFrame:
    """Mean value by hour of day for weekdays and weekends (empty without dates)."""
    if "date" not in df.columns:
        return pd.DataFrame(columns=["hour", "weekday", "weekend"])
    ts = pd.to_datetime(df["date"])
    v = df[channel].to_numpy(dtype=float)
    hours = ts.dt.hour.to_numpy()
    weekend = ts.dt.day_of_week.to_numpy() >= 5
    rows = []
    for h in range(24):
        m = hours == h
        rows.append({
            "hour": h,
            "weekday": float(v[m & ~weekend].mean()) if (m & ~weekend).any() else np.nan,
            "weekend": float(v[m & weekend].mean()) if (m & weekend).any() else np.nan,
        })
    return pd.DataFrame(rows)


def consumption_report(df: pd.DataFrame, channel: str, period: pd.Timedelta | None = None) -> pd.DataFrame:
    """Daily (or weekly/monthly) totals of one channel, with ``date`` and ``total`` columns."""
    if "date" not in df.columns:
        return pd.DataFrame(columns=["date", "total", "mean", "peak"])
    p = period if period is not None else infer_period(df)
    rule = "D" if p is None or p <= pd.Timedelta(hours=6) else ("W" if p <= pd.Timedelta(days=2) else "MS")
    s = pd.Series(df[channel].to_numpy(dtype=float), index=pd.to_datetime(df["date"]))
    g = s.resample(rule)
    return pd.DataFrame({"date": g.sum().index, "total": g.sum().to_numpy(),
                         "mean": g.mean().to_numpy(), "peak": g.max().to_numpy()})


# --------------------------------------------------------------------------- wastage
def _clip01(x: float) -> float:
    """Clip a number to [0, 1] (NaN becomes 0)."""
    return float(np.clip(0.0 if np.isnan(x) else x, 0.0, 1.0))


def is_working_hours(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask of Monday-Friday, 08:00-18:59 (needs a date column)."""
    ts = pd.to_datetime(df["date"])
    return ((ts.dt.day_of_week < 5) & (ts.dt.hour >= 8) & (ts.dt.hour < 19)).to_numpy()


def wastage_indicators(
    df: pd.DataFrame, channel: str, period: pd.Timedelta | None = None,
) -> WastageReport:
    """Three descriptive wastage indicators and a 0-100 heuristic score.

    Components (each mapped linearly to [0, 1], then averaged):

    * off-hours ratio: mean load outside working hours / mean load in working hours,
      0 at <= 0.25 and 1 at >= 1.0 (a building that draws the same load at night wastes it);
    * base-load ratio: 5th percentile / mean, 0 at <= 0.15 and 1 at >= 0.60;
    * peak-to-mean ratio: peak / mean, 0 at <= 2 and 1 at >= 5 (a peaky profile wastes capacity).

    ``off_hours_excess`` sums the load above the base load outside working hours. If the values
    are kW and the period is one hour, this is a kWh estimate of avoidable off-hours energy.
    A series with negative values (for example a temperature or a signed load) gets
    ``level == "not available"`` and no ratios, because the indicators need a non-negative
    consumption series.

    Args:
        df: Frame from :func:`load_energy_csv` (needs ``date``).
        channel: Channel name.
        period: Sampling period; inferred from the dates if None.

    Returns:
        :class:`WastageReport`.

    Raises:
        EnergyDataError: If the frame has no date column (no schedule can be inferred).
    """
    if "date" not in df.columns:
        raise EnergyDataError("Wastage indicators need a date column to know working hours.")
    p = period if period is not None else infer_period(df)
    v = df[channel].to_numpy(dtype=float)
    stats = consumption_stats(v)
    notes = [
        "Assumes a building-like schedule: working hours are Monday-Friday 08:00-19:00.",
        "Indicators are descriptive, not a measured savings estimate.",
    ]
    if (v < 0).any() or stats["mean"] <= 0 or stats["peak"] <= 0:
        notes.insert(0, "The series has negative or zero values; the ratios need a non-negative "
                        "consumption series, so no wastage score is given.")
        return WastageReport(0, "not available", float("nan"), float("nan"), float("nan"), 0.0,
                             {"off_hours": 0.0, "base_load": 0.0, "peakiness": 0.0}, notes)

    work = is_working_hours(df)
    off = ~work
    working_mean = float(v[work].mean()) if work.any() else stats["mean"]
    off_mean = float(v[off].mean()) if off.any() else stats["mean"]
    off_ratio = off_mean / working_mean if working_mean > 0 else float("nan")
    base_ratio = stats["base"] / stats["mean"]
    peak_ratio = stats["peak"] / stats["mean"]

    c1 = _clip01((off_ratio - 0.25) / 0.75)
    c2 = _clip01((base_ratio - 0.15) / 0.45)
    c3 = _clip01((peak_ratio - 2.0) / 3.0)
    score = int(round(100 * float(np.mean([c1, c2, c3]))))
    level = "low" if score < 34 else ("medium" if score < 67 else "high")
    if np.isnan(off_ratio):
        notes.append("Working-hours load is zero, so the off-hours ratio is not defined.")

    excess = float(np.clip(v[off] - stats["base"], 0.0, None).sum()) if off.any() else 0.0
    if p is not None and p > pd.Timedelta(hours=6):
        notes.append("The series is daily or coarser, so the hour-of-day split is approximate.")
    return WastageReport(score, level, off_ratio, base_ratio, peak_ratio, excess,
                         {"off_hours": c1, "base_load": c2, "peakiness": c3}, notes)

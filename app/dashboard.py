"""SAGE Energy Monitor: a product-style dashboard for meter data, forecasts and alarms.

    streamlit run app/dashboard.py

Runs offline on CPU with the checkpoints in app/assets. Sources: the ETTh1 sample (load proxy),
a real electricity sample (hourly kWh) and any uploaded meter CSV. The original single-window
demo (app/streamlit_app.py) is unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.demo_core import Assets, load_assets, max_start  # noqa: E402
from app.energy_core import (  # noqa: E402
    EnergyDataError, alert_report, consumption_report, consumption_stats, default_threshold,
    demand_profile, detect_alerts, frequency_label, infer_period, load_energy_csv, refractory_for,
    run_window, summarize_channels, wastage_indicators,
)
from app.energy_plots import (  # noqa: E402
    plot_daily, plot_forecast, plot_gate_vs_burst, plot_leaderboard, plot_outlook, plot_profile,
    plot_routing_timeline, plot_scores, plot_series_with_alerts, plot_window_diagnostics,
    set_theme as set_plot_theme,
)
from app.hybrid_core import (  # noqa: E402
    NAIVE_LABEL, backtest, demand_breaches, prediction_band, routing_stats, routing_timeline,
)
from app.energy_value import (  # noqa: E402
    UNITS, Insight, Tariff, build_insights, hours_per_step, to_kwh, week_over_week, cost_summary, forecast_outlook, format_co2, format_energy, format_money,
    money_ready, report_markdown, total_saving,
)
from sage.utils.anomaly import online_scores  # noqa: E402
from sage.utils.plotting import apply_style, plt  # noqa: E402

ELECTRICITY_SAMPLE = Path(__file__).resolve().parent / "assets" / "electricity_sample.csv"
MAX_TABLE_ASSETS = 24
STATUS_PRIORITY = {"Alert": 0, "Watch": 1, "Normal": 2}
STATUS_LABEL = {"Alert": "🔴 Open alert", "Watch": "🟠 Watch", "Normal": "🟢 Normal"}

LIGHT_THEME = {
    "BG": "#F5F7FA", "SURFACE": "#FFFFFF", "CARD": "#FFFFFF", "TEXT": "#101828",
    "MUTED": "#667085", "LINE": "#E4E7EC", "PRIMARY": "#0F766E", "PRIMARY_SOFT": "#CCFBF1",
    "ACTIVE_TAB": "#E6FFFA", "CARD_SHADOW": "0 1px 2px rgba(16, 24, 40, .05)",
    "HERO": "linear-gradient(135deg, #0F766E 0%, #115E59 58%, #134E4A 100%)",
    "HERO_SHADOW": "0 12px 30px rgba(15, 118, 110, .22)", "HERO_TEXT": "#D1FAE5",
    "OK_BG": "#ECFDF3", "OK_FG": "#027A48", "OK_BD": "#ABEFC6",
    "WARN_BG": "#FFFAEB", "WARN_FG": "#B54708", "WARN_BD": "#FEDF89",
    "BAD_BG": "#FEF3F2", "BAD_FG": "#B42318", "BAD_BD": "#FECDCA",
    "NEUTRAL_BG": "#F2F4F7", "NEUTRAL_FG": "#344054", "NEUTRAL_BD": "#EAECF0",
}

DARK_THEME = {
    "BG": "#0B1220", "SURFACE": "#111C2E", "CARD": "#132034", "TEXT": "#E6EDF3",
    "MUTED": "#98A9C2", "LINE": "#22324A", "PRIMARY": "#2DD4BF", "PRIMARY_SOFT": "#134E4A",
    "ACTIVE_TAB": "rgba(45, 212, 191, .12)", "CARD_SHADOW": "0 1px 2px rgba(0, 0, 0, .40)",
    "HERO": "linear-gradient(135deg, #0F766E 0%, #0B4F4A 55%, #0A2E33 100%)",
    "HERO_SHADOW": "0 14px 34px rgba(0, 0, 0, .50)", "HERO_TEXT": "#C7F9EF",
    "OK_BG": "rgba(50, 213, 131, .12)", "OK_FG": "#6CE9A6", "OK_BD": "rgba(50, 213, 131, .30)",
    "WARN_BG": "rgba(253, 176, 34, .12)", "WARN_FG": "#FEC84B", "WARN_BD": "rgba(253, 176, 34, .30)",
    "BAD_BG": "rgba(249, 112, 102, .12)", "BAD_FG": "#FDA29B", "BAD_BD": "rgba(249, 112, 102, .30)",
    "NEUTRAL_BG": "#16233A", "NEUTRAL_FG": "#C7D2E4", "NEUTRAL_BD": "#22324A",
}

CSS_TEMPLATE = """
<style>
html, body, [data-testid="stAppViewContainer"] { background: @BG@; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"], [data-testid="stStatusWidget"], [data-testid="stToolbarActions"],
[data-testid="stDecoration"] { display: none !important; }
.topbar { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap;
        padding: 4px 0 16px; margin-bottom: 14px; border-bottom: 1px solid @LINE@; }
.topbar .eyebrow { font-size: .68rem; letter-spacing: .16em; text-transform: uppercase; color: @PRIMARY@; font-weight: 700; }
.topbar .title { font-size: 1.75rem; font-weight: 700; color: @TEXT@; letter-spacing: -.02em; line-height: 1.2; }
.topbar .sub { color: @MUTED@; font-size: .85rem; margin-top: 2px; }
.topbar .statusbar { margin: 0; }
.feats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 4px 0 6px; }
.feat { background: @CARD@; border: 1px solid @LINE@; border-radius: 14px; padding: 12px 14px; box-shadow: @CARD_SHADOW@; }
.feat .n { font-size: .68rem; font-weight: 700; color: @PRIMARY@; letter-spacing: .1em; }
.feat .h { font-weight: 700; color: @TEXT@; font-size: .95rem; margin: 2px 0 4px; }
.feat .d { color: @MUTED@; font-size: .8rem; line-height: 1.35; min-height: 54px; }
.feat .w { color: @PRIMARY@; font-size: .74rem; font-weight: 600; margin-top: 6px; }
.intro { background: @PRIMARY_SOFT@22; border: 1px solid @LINE@; border-left: 4px solid @PRIMARY@; border-radius: 10px;
        padding: 9px 14px; margin: 4px 0 14px; font-size: .84rem; color: @TEXT@; line-height: 1.5; }
@media (max-width: 1100px) { .feats { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.brand-sub { font-weight: 500; color: @MUTED@; font-size: .9rem; }
.side-h { font-size: .7rem; letter-spacing: .12em; text-transform: uppercase; color: @MUTED@; font-weight: 700;
        margin: 6px 0 4px; }
div[data-testid="stMetricDelta"] { font-size: .78rem; }
.block-container { padding-top: 2.2rem; padding-bottom: 2.4rem; max-width: 1500px; color: @TEXT@; }
[data-testid="stSidebar"] { background: @SURFACE@; border-right: 1px solid @LINE@; }
[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
.hero { background: @HERO@; border-radius: 20px; padding: 26px 30px; color: #fff; margin-bottom: 14px;
        box-shadow: @HERO_SHADOW@; overflow: hidden; position: relative; }
.hero:after { content: ""; position: absolute; right: -50px; top: -70px; width: 230px; height: 230px;
        border-radius: 50%; background: rgba(255, 255, 255, .07); }
.hero .eyebrow { font-size: .70rem; letter-spacing: .17em; text-transform: uppercase; opacity: .85; }
.hero h1 { color: #fff; font-size: 2.1rem; margin: .2rem 0 .3rem; font-weight: 700; line-height: 1.12;
        letter-spacing: -.02em; }
.hero p { color: @HERO_TEXT@; margin: 0; font-size: .96rem; max-width: 780px; }
.statusbar { display: flex; gap: 8px; flex-wrap: wrap; margin: 2px 0 18px; }
.pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px;
        font-size: .78rem; font-weight: 600; border: 1px solid transparent; }
.pill.ok { background: @OK_BG@; color: @OK_FG@; border-color: @OK_BD@; }
.pill.warn { background: @WARN_BG@; color: @WARN_FG@; border-color: @WARN_BD@; }
.pill.bad { background: @BAD_BG@; color: @BAD_FG@; border-color: @BAD_BD@; }
.pill.neutral { background: @NEUTRAL_BG@; color: @NEUTRAL_FG@; border-color: @NEUTRAL_BD@; }
div[data-testid="stMetric"] { background: @CARD@; border: 1px solid @LINE@; border-radius: 16px;
        padding: 15px 17px; box-shadow: @CARD_SHADOW@; }
div[data-testid="stMetricLabel"] p { color: @MUTED@; font-size: .72rem; text-transform: uppercase; letter-spacing: .05em; }
div[data-testid="stMetricValue"] { color: @TEXT@; font-size: 1.55rem; }
div[data-testid="stDataFrame"] { border: 1px solid @LINE@; border-radius: 14px; overflow: hidden; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid @LINE@; }
.stTabs [data-baseweb="tab"] { padding: 8px 15px; border-radius: 10px 10px 0 0; }
.stTabs [aria-selected="true"] { color: @PRIMARY@; background: @ACTIVE_TAB@; }
h2, h3 { color: @TEXT@; letter-spacing: -.01em; }
[data-testid="stCaptionContainer"] p { color: @MUTED@; }
.brand { display: flex; align-items: center; gap: 9px; font-weight: 700; font-size: 1.02rem; color: @TEXT@; }
.brand-dot { width: 10px; height: 10px; border-radius: 50%; background: @PRIMARY@; box-shadow: 0 0 0 4px @PRIMARY_SOFT@; }
.small { color: @MUTED@; font-size: .8rem; }
.theme-note { color: @MUTED@; font-size: .74rem; margin-top: 10px; }
.footer { color: @MUTED@; font-size: .75rem; margin-top: 22px; }
.action { background: @CARD@; border: 1px solid @LINE@; border-left: 5px solid @NEUTRAL_FG@; border-radius: 14px;
        padding: 13px 17px; margin-bottom: 10px; box-shadow: @CARD_SHADOW@; color: @TEXT@; }
.action.high { border-left-color: @BAD_FG@; }
.action.medium { border-left-color: @WARN_FG@; }
.action.info { border-left-color: @PRIMARY@; }
.action .t { font-weight: 700; font-size: .98rem; margin-bottom: 3px; }
.action .d { color: @TEXT@; font-size: .88rem; }
.action .a { color: @MUTED@; font-size: .85rem; margin-top: 5px; }
.action .save { color: @OK_FG@; font-weight: 700; }
.tag { display: inline-block; font-size: .66rem; font-weight: 700; letter-spacing: .06em; padding: 2px 8px;
        border-radius: 999px; margin-right: 8px; vertical-align: 2px; }
.tag.high { background: @BAD_BG@; color: @BAD_FG@; }
.tag.medium { background: @WARN_BG@; color: @WARN_FG@; }
.tag.info { background: @PRIMARY_SOFT@; color: @PRIMARY@; }
.arch { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin: 6px 0 14px; }
.arch .box { background: @CARD@; border: 1px solid @LINE@; border-radius: 12px; padding: 9px 12px; font-weight: 600;
        font-size: .84rem; color: @TEXT@; text-align: center; box-shadow: @CARD_SHADOW@; }
.arch .box span { font-weight: 400; color: @MUTED@; font-size: .74rem; }
.arch .box.hl { border-color: #F79009; }
.arch .box.mamba { border-left: 5px solid #2563EB; }
.arch .box.tr { border-left: 5px solid #EA580C; }
.arch .arr { color: @MUTED@; font-size: 1.2rem; }
.arch .stack { display: flex; flex-direction: column; gap: 4px; align-items: stretch; }
.arch .x { color: @MUTED@; font-size: .72rem; text-align: center; }
.expert { background: @CARD@; border: 1px solid @LINE@; border-radius: 14px; padding: 12px 15px; font-size: .86rem;
        color: @TEXT@; min-height: 98px; box-shadow: @CARD_SHADOW@; }
.expert.mamba { border-top: 4px solid #2563EB; }
.expert.tr { border-top: 4px solid #EA580C; }
.expert.ex { border-top: 4px solid #F79009; }
@media (max-width: 760px) {
  .block-container { padding-top: 4.2rem; }
  .hero { padding: 20px 22px; }
  .hero h1 { font-size: 1.65rem; }
}
</style>
"""


def _css(dark: bool) -> str:
    """Return the page CSS for the active theme."""
    css = CSS_TEMPLATE
    for key, value in (DARK_THEME if dark else LIGHT_THEME).items():
        css = css.replace(f"@{key}@", value)
    return css

METHOD = """
**Model.** SAGE-TS mixes Mamba and Transformer experts per input patch and layer. A causal Haar
wavelet score is computed from the lookback only and drives the separate anomaly flag. The bundled
ETTh1 checkpoint uses a learned-balanced router, a linear skip path and parameter-matched size.
Its learned gate is not guaranteed to follow burstiness. This variant was selected on development
validation and did not improve over Transformer-only on held-out ETTm1.

**Fleet status.** Each asset is scanned with its own threshold: the training 99th percentile for
the ETTh1 sample, else the 99th percentile of that series' leading calibration period (15% of the
series, at least 2 x lookback). `Alert` means at least one alarm event, `Watch` means the wastage
level is medium or high, and `Normal` means neither.

**Alerts.** A step is flagged when its causal burstiness score is above the threshold. Steps
within one day of each other form one event. No labels are needed.

**Consumption report.** Totals and peaks per day (week or month for coarse data), plus the mean
value by hour of day for weekdays and weekends.

**Wastage indicators.** Three descriptive ratios: off-hours load against working-hours load,
base load against mean load, and peak against mean. Their average maps to a 0-100 score.
Working hours are Monday-Friday 08:00-19:00. The indicators need a non-negative consumption
series; a signed series gets `not available`.

**Action Center, cost and carbon.** Energy per reading is the reading itself (kWh) or power times
the sampling period (kW). Cost = energy x tariff and carbon = energy x grid factor, both editable
in the sidebar. Each large alarm event is compared with the usual load at the same hour and day
type (weekday or weekend) to say how far off it is and what it cost. Monthly savings use two stated
assumptions: 25% of the off-hours load above the base load is avoidable, and the always-on base
load can drop by 10%. The forecast outlook prices the next horizon after the last reading.

**Hybrid Engine.** Shows which expert handled each reading (gate per patch, mapped back to time),
whether the gate follows the burstiness score (correlation over rolling windows of the asset), and a
rolling backtest of every model on the focused asset: one 96-step forecast per day, error as WAPE
(total absolute error / total consumption), split into calm and bursty windows (top 10% lookback
burstiness), with CPU latency and parameter count. The burst-aware checkpoint is the ETTh1
`wavelet_calibrated` run (seed 0) from the 3-seed grid in docs/results.md; the validation-selected one
is the Stage B upgrade model. The forecast band is the 10th-90th percentile of the model's own backtest
errors on the asset.

**Why this alarm.** On the labelled NAB benchmark (7 real series) the wavelet burstiness score had
the best event F1 (0.283) and about 30% fewer false alarms than a rolling z-score (1.78 against
2.54 per 1,000 steps). Fewer false alarms means operators keep trusting the alerts.

**Honest limits.** The ETTh1 sample is load and oil-temperature data, not a metered building.
The electricity sample is real consumption, but the forecast checkpoint was trained on ETTh1, so
its forecast there is a transfer demo. The forecast model was not trained on your uploaded
series. Raw-unit errors on one window are anecdotal. The wastage score is a heuristic, not a
measured saving.
"""


@st.cache_resource(show_spinner="Loading model...")
def get_assets() -> Assets:
    """Load the exported checkpoints once per server process."""
    return load_assets()


def _fmt(x: float, digits: int = 2) -> str:
    """Format a number, or show n/a for NaN."""
    return f"{x:.{digits}f}" if np.isfinite(x) else "n/a"


def _close(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


def _error_table(res) -> pd.DataFrame:
    """MSE and MAE per forecast against the truth, in the raw units of the data."""
    if res.truth is None:
        return pd.DataFrame(columns=["model", "MSE", "MAE"])
    return pd.DataFrame([
        {"model": k, "MSE": float(np.mean((v - res.truth) ** 2)), "MAE": float(np.mean(np.abs(v - res.truth)))}
        for k, v in res.forecasts.items()
    ])


FEATURES = [
    ("01", "Fleet monitoring", "Scans every meter and ranks sites by open alerts, wastage risk and cost.", "This page"),
    ("02", "Action Center", "Turns alarms and waste into a ranked to-do list with the ₹ each action saves, "
     "plus a one-click report.", "Action Center"),
    ("03", "Hybrid forecasting", "Mamba + Transformer experts, routed patch by patch by burstiness, forecast the "
     "next 96 h with a P10–P90 band.", "Forecast · Hybrid Engine"),
    ("04", "Anomaly alerts", "A causal wavelet burstiness score flags surges and drops. On the NAB benchmark: best "
     "F1, ~30% fewer false alarms than a z-score.", "Alerts"),
    ("05", "Demand-limit guard", "Warns before the forecast crosses your contracted maximum demand, so you avoid "
     "excess-demand penalties.", "Forecast · Billing & limits"),
    ("06", "Consumption & wastage", "Daily totals, weekday/weekend hourly profiles and a 0–100 score for night "
     "load, base load and peaks.", "Consumption · Wastage"),
    ("07", "Cost & carbon", "Converts every kWh to ₹ and t CO₂ with your tariff and grid factor; week-over-week "
     "change.", "KPI cards · Billing & limits"),
    ("08", "Model transparency", "Shows which expert handled each reading and how every model scores on your own "
     "data.", "Hybrid Engine · Method"),
]


def _features_html() -> str:
    """Grid of feature cards: what each part of the product does and where to find it."""
    cards = "".join(
        f'<div class="feat"><div class="n">{n}</div><div class="h">{h}</div><div class="d">{d}</div>'
        f'<div class="w">→ {w}</div></div>' for n, h, d, w in FEATURES
    )
    return f'<div class="feats">{cards}</div>'


def _intro(what: str, how: str) -> None:
    """One-line explainer at the top of a tab: what it shows and how to use it."""
    st.markdown(f'<div class="intro"><b>What this shows.</b> {what}<br><b>How to use it.</b> {how}</div>',
                unsafe_allow_html=True)


SITE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _tab_from_query(labels: list[str]) -> str | None:
    """Tab to open first from the ``?tab=`` URL parameter (e.g. ``?tab=trend``, ``?tab=hybrid``), else None."""
    want = str(st.query_params.get("tab", "")).strip().lower().replace("-", " ").replace("_", " ")
    if not want:
        return None
    for label in labels:
        name = label.split(": ", 1)[-1].lower()
        if name == want or name.split()[0] == want:
            return label
    return None


def _site_names(channels: list[str], source: str) -> dict[str, str]:
    """Friendly site names: Site A, B, ... for the anonymous electricity meters, else the column name."""
    if source == "Sample electricity (kWh)":
        return {c: f"Site {SITE_LETTERS[i % 26]}" for i, c in enumerate(channels)}
    return {c: c for c in channels}


def _hours_since(r, n_rows: int, step_h: float) -> float:
    """Hours between the end of a site's most recent alarm event and the last reading (inf if none)."""
    return float("inf") if r.last_alarm_step is None else (n_rows - 1 - r.last_alarm_step) * step_h


def _hours_since_events(alerts, n_rows: int, step_h: float) -> float:
    """Hours since the most recent alarm event of an :class:`AlertResult` (inf if none)."""
    return float("inf") if not alerts.events else (n_rows - 1 - int(alerts.events[-1][-1])) * step_h


def _site_status(r, n_rows: int, step_h: float) -> str:
    """Alert = alarm in the last 48 h; Watch = alarm in the last 7 days or high wastage; else Normal."""
    h = _hours_since(r, n_rows, step_h)
    if h <= 48:
        return "Alert"
    if h <= 7 * 24 or r.wastage_level == "high":
        return "Watch"
    return "Normal"


def _ago(hours: float) -> str:
    """'5 h ago', '3 d ago' or an em dash."""
    if not np.isfinite(hours):
        return "—"
    return "now" if hours < 1 else (f"{hours:.0f} h ago" if hours < 48 else f"{hours / 24:.0f} d ago")


def _action_card(item, currency: str) -> str:
    """HTML card for one action item (text is escaped)."""
    from html import escape

    save = (f' <span class="save">{escape(format_money(item.monthly_saving, currency))} / month</span>'
            if item.monthly_saving else "")
    label = {"high": "ACT NOW", "medium": "REVIEW", "info": "INFO"}[item.severity]
    return (f'<div class="action {item.severity}"><div class="t"><span class="tag {item.severity}">{label}</span>'
            f'{escape(item.title)}</div><div class="d">{escape(item.detail)}</div>'
            f'<div class="a">→ {escape(item.action)}{save}</div></div>')


BURST_AWARE = "Burst-aware (wavelet-calibrated)"
SELECTED = "Validation-selected (learned-balanced)"


def _router_options(assets: Assets) -> dict[str, tuple]:
    """Display label -> (model, short name) for every SAGE-TS checkpoint, burst-aware first."""
    out = {}
    if "sage_wavelet_calibrated" in assets.variants:
        out[BURST_AWARE] = (assets.variants["sage_wavelet_calibrated"], "sage_wavelet_calibrated")
    out[SELECTED] = (assets.sage, f"sage_{assets.meta['router']}")
    return out


@st.cache_data(show_spinner="Backtesting the models on this asset...", max_entries=32)
def _backtest_cached(key: str, values: np.ndarray, _models: dict, L: int, H: int, stride: int):
    """Rolling-origin backtest, cached per data source, asset and model set (``key``)."""
    return backtest(_models, values, L, H, stride=stride)


@st.cache_data(show_spinner="Tracing the expert routing...", max_entries=32)
def _timeline_cached(key: str, values: np.ndarray, _sage, L: int, patch_len: int, stride: int):
    """Per-step routing timeline, cached per data source, asset and router (``key``)."""
    return routing_timeline(_sage, values, L, patch_len, stride)


@st.cache_data(show_spinner=False, max_entries=32)
def _stats_cached(key: str, x: np.ndarray, _sage):
    """Routing statistics, cached per data source, asset and router (``key``)."""
    return routing_stats(_sage, x)


ARCH_HTML = """
<div class="arch">
  <div class="box">Meter history<br><span>last 96 readings</span></div><div class="arr">→</div>
  <div class="box">Patches<br><span>16 steps, stride 8</span></div><div class="arr">→</div>
  <div class="box hl">Wavelet burstiness<br><span>causal Haar score</span></div><div class="arr">→</div>
  <div class="box hl">Router g<br><span>0 calm · 1 bursty</span></div><div class="arr">→</div>
  <div class="stack">
    <div class="box mamba">Mamba expert<br><span>calm: trends, daily rhythm</span></div>
    <div class="x">⇅ cross-attention in every layer</div>
    <div class="box tr">Transformer expert<br><span>bursts: exact recall of past events</span></div>
  </div><div class="arr">→</div>
  <div class="box">(1 − g)·Mamba + g·Transformer<br><span>+ linear skip → forecast</span></div>
</div>
"""


def _latest_outlook(sage, assets: Assets, df: pd.DataFrame, channels: list[str], ch: str, period, tariff, unit):
    """Forecast the horizon after the last reading and express it in money terms."""
    L = assets.L
    res = run_window(sage, {}, df[channels].to_numpy(dtype=float), len(df) - L, L, assets.H)
    y = next(iter(res.forecasts.values()))[:, channels.index(ch)]
    last = pd.to_datetime(df["date"]).iloc[-1] if "date" in df.columns else None
    return forecast_outlook(y, last, period, tariff, unit)


def _source_data(assets: Assets, source: str, upload) -> tuple[pd.DataFrame, str]:
    """Load and validate the chosen data source."""
    L = assets.L
    if source == "Upload meter CSV":
        if upload is None:
            st.info("Upload a CSV with an optional date column and one or more numeric channel columns, "
                    f"at least {L} rows. UCI Electricity Load Diagrams exports work after conversion to CSV.")
            st.stop()
        try:
            return load_energy_csv(upload, L), upload.name
        except EnergyDataError as e:
            st.error(str(e))
            st.stop()
    if source == "Sample electricity (kWh)":
        try:
            return load_energy_csv(ELECTRICITY_SAMPLE, L), "Electricity sample"
        except EnergyDataError as e:
            st.error(str(e))
            st.stop()
    return assets.sample.copy(), "ETTh1 sample"


def _hybrid_engine(df: pd.DataFrame, ch: str, values: np.ndarray, routers: dict, router_label: str,
                   sage_model, sage_name: str, assets: Assets, bt_table: pd.DataFrame, label: str) -> None:
    """Hybrid Engine tab: architecture, routing timeline, gate behaviour and the model leaderboard."""
    L, H = assets.L, assets.H
    mc = assets.meta["model_cfg"]
    st.subheader("Inside SAGE-TS: two experts, routed by burstiness")
    st.markdown(ARCH_HTML, unsafe_allow_html=True)
    e1, e2, e3 = st.columns(3)
    e1.markdown('<div class="expert mamba"><b>Mamba (state space)</b><br>Reads the history left to right and '
                'keeps a running summary. Linear in length, ideal for calm load, trends and the daily rhythm.</div>',
                unsafe_allow_html=True)
    e2.markdown('<div class="expert tr"><b>Transformer (attention)</b><br>Compares every patch with every other '
                'patch, so it can recall the exact shape of a past surge, start-up or shutdown.</div>',
                unsafe_allow_html=True)
    e3.markdown('<div class="expert ex"><b>Exchange + router</b><br>The experts read each other through '
                'cross-attention in every layer; the router g decides, patch by patch, whose view counts.</div>',
                unsafe_allow_html=True)

    starts = list(range(0, len(values) - L + 1, max(1, L // 4)))
    x = np.stack([values[s : s + L] for s in starts])[..., None]
    key = f"{label}|{len(df)}|{ch}"
    stats = {name: _stats_cached(f"{key}|{name}", x, model) for model, name in routers.values()}
    s = stats[sage_name]
    st.write("")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Patches to Transformer", f"{100 * s.transformer_share[-1]:.0f}%",
              help="Share of patches with gate g > 0.5 in the last layer, over rolling windows of this asset.")
    r2.metric("Patches to Mamba", f"{100 * (1 - s.transformer_share[-1]):.0f}%")
    r3.metric("Gate on bursty / calm", f"{s.gate_bursty:.2f} / {s.gate_calm:.2f}",
              help="Mean gate on the burstiest 10% of patches vs the calmer half (1 = all Transformer).")
    r4.metric("corr(burstiness, gate)", f"{s.corr[-1]:+.2f}",
              help="Positive means bursty patches go to the Transformer, as designed.")

    st.markdown(f"##### Who handled what: {ch}, routed by `{sage_name}`")
    tl = _timeline_cached(f"{key}|{sage_name}", values, sage_model, L, mc["patch_len"], mc["stride"])
    _close(plot_routing_timeline(df, ch, tl.gates, tl.burstiness))
    st.caption("Line colour = the expert mix for each reading (blue Mamba, orange Transformer), one strip per layer, "
               "and the wavelet burstiness underneath. Calm stretches go to Mamba; jumps, start-ups and "
               "shutdowns go to the Transformer.")

    st.markdown("##### Does the gate follow burstiness? Both routers on this asset")
    _close(plot_gate_vs_burst({name: stats[name] for _, name in routers.values()}))
    st.caption("Each dot is one patch. The burst-aware router is a smooth rule plus a learned correction, so the gate "
               "rises with burstiness. The validation-selected router learned its gate freely with a "
               "load-balancing loss and does not follow burstiness (docs/results.md, section 6).")

    st.markdown("##### Model leaderboard on this asset (rolling backtest)")
    if bt_table.empty:
        st.info(f"The backtest needs at least {L + H} rows.")
        return
    shown = bt_table.copy()
    for c in ("WAPE", "WAPE calm", "WAPE bursty"):
        shown[c] = 100 * shown[c]
    shown = shown.sort_values("WAPE")
    shown["ms / forecast"] = [f"{x:.1f}" if np.isfinite(x) else "–" for x in shown["ms / forecast"]]
    shown["params"] = [f"{int(x):,}" if x else "–" for x in shown["params"]]
    _close(plot_leaderboard(bt_table, sage_name))
    st.dataframe(shown, hide_index=True, width="stretch", column_config={
        "model": "Model",
        "WAPE": st.column_config.NumberColumn("Error % (all)", format="%.2f"),
        "WAPE calm": st.column_config.NumberColumn("Error % (calm)", format="%.2f"),
        "WAPE bursty": st.column_config.NumberColumn("Error % (bursty)", format="%.2f"),
        "MAE": st.column_config.NumberColumn("MAE", format="%.3f"),
        "ms / forecast": st.column_config.TextColumn("ms / forecast (CPU)"),
        "params": st.column_config.TextColumn("Params"),
        "windows": st.column_config.NumberColumn("Windows", format="%d"),
    })
    st.caption(f"Error % = WAPE, total absolute error as a share of actual consumption, over {int(bt_table['windows'].iloc[0])} "
               f"rolling {H}-step forecasts (one start per day). Bursty = the 10% of windows with the burstiest "
               f"lookback. `{NAIVE_LABEL}` is the reference every forecaster has to beat. All checkpoints were "
               "trained on ETTh1 and are applied here without retraining. On the ETT test sets (3 seeds) SAGE-TS "
               "is within seed noise of Transformer-only; its extra value is the routing view and the "
               "burstiness alarm shown here.")


def main() -> None:
    """Build the dashboard page."""
    st.set_page_config(page_title="SAGE Energy Monitor", page_icon="⚡", layout="wide")
    dark = getattr(st.context.theme, "type", None) == "dark"
    apply_style()
    set_plot_theme(dark)
    plt.rcParams["axes.grid"] = False
    st.markdown(_css(dark), unsafe_allow_html=True)

    try:
        assets = get_assets()
    except (FileNotFoundError, ValueError) as e:
        st.error(f"Cannot load the demo assets: {e}")
        st.stop()
    L, H = assets.L, assets.H

    with st.sidebar:
        st.markdown('<div class="brand"><span class="brand-dot"></span> SAGE-TS <span class="brand-sub">Energy</span></div>',
                    unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="side-h">Data source</div>', unsafe_allow_html=True)
        sources = ["Sample electricity (kWh)"] if ELECTRICITY_SAMPLE.exists() else []
        sources += ["Sample ETTh1 (load proxy)", "Upload meter CSV"]
        source = st.radio("Source", sources, label_visibility="collapsed")
        upload = st.file_uploader("CSV: optional date column, then numeric channels", type=["csv"]) \
            if source == "Upload meter CSV" else None

    df, label = _source_data(assets, source, upload)
    channels = [c for c in df.columns if c != "date"]
    period = infer_period(df)
    thresholds = assets.thresholds if source == "Sample ETTh1 (load proxy)" else None
    names = _site_names(channels, source)
    money = money_ready(df, channels)

    with st.sidebar:
        st.markdown(f'<div class="small">{label} · {len(df):,} rows · {frequency_label(period)} · '
                    f'{len(channels)} meters</div>', unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="side-h">Forecast engine</div>', unsafe_allow_html=True)
        routers = _router_options(assets)
        with st.expander("Billing & limits", expanded=False):
            if money:
                price = st.number_input("Tariff (₹ per kWh)", 0.0, 100.0, 8.0, 0.5,
                                        help="Commercial tariffs in India are roughly ₹7-10 per kWh.")
                co2 = st.number_input("Grid factor (kg CO₂ per kWh)", 0.0, 2.0, 0.71, 0.01,
                                      help="Indian grid average is about 0.71 (CEA CO₂ baseline database).")
                unit = st.radio("Meter readings are", UNITS, horizontal=False)
                limit = st.number_input("Contracted demand limit (0 = off)", 0.0, 1e9, 0.0, 10.0,
                                        help="Maximum demand in the units of the readings (e.g. kW). The forecast "
                                             "is checked against it and breaches become an Action Center item.")
                tariff = Tariff(price, co2)
            else:
                st.caption("Billing needs a dated, non-negative consumption series (electricity sample or "
                           "an uploaded meter CSV).")
                tariff, unit, limit = Tariff(), UNITS[0], 0.0
        router_label = st.radio("SAGE-TS router", list(routers),
                                help="Both are trained SAGE-TS checkpoints (ETTh1, lookback 96, horizon 96).")
        sage_model, sage_name = routers[router_label]
        st.markdown(f'<div class="small">{sage_name} · lookback {L} h · horizon {H} h · CPU</div>',
                    unsafe_allow_html=True)
        with st.expander("How it works"):
            st.markdown("Each 16-step patch is mixed between a **Mamba** expert (calm, linear-time memory) and a "
                        "**Transformer** expert (bursts, exact recall), and the two exchange information through "
                        "cross-attention in every layer. The **burst-aware** router sets the mix from the causal "
                        "wavelet burstiness score. The validation-selected checkpoint's learned-balanced gate is "
                        "learned and may not align with that score. See the Hybrid Engine tab.")

    summaries = summarize_channels(df, L, thresholds=thresholds, period=period, max_channels=MAX_TABLE_ASSETS)
    step_h = hours_per_step(period)
    status = {r.channel: _site_status(r, len(df), step_h) for r in summaries}
    order = sorted(summaries, key=lambda r: (STATUS_PRIORITY[status[r.channel]],
                                             _hours_since(r, len(df), step_h), -(r.wastage_score or 0)))
    n_alert = sum(status[r.channel] == "Alert" for r in order)
    n_watch = sum(status[r.channel] == "Watch" for r in order)
    n_normal = sum(status[r.channel] == "Normal" for r in order)
    through = f" · data through {pd.to_datetime(df['date']).iloc[-1]:%d %b %Y, %H:%M}" if "date" in df.columns else ""
    st.markdown(
        f'<div class="topbar"><div><div class="eyebrow">SAGE-TS Energy Monitor</div>'
        f'<div class="title">Portfolio overview</div>'
        f'<div class="sub">{label} · {len(order)} sites · {frequency_label(period)}{through}</div></div>'
        f'<div class="statusbar">'
        f'<span class="pill bad">● {n_alert} open alert{"s" if n_alert != 1 else ""}</span>'
        f'<span class="pill warn">● {n_watch} watch</span>'
        f'<span class="pill ok">● {n_normal} normal</span>'
        f'</div></div>', unsafe_allow_html=True)

    with st.expander("What this platform does: 8 features at a glance", expanded=True):
        st.markdown(_features_html(), unsafe_allow_html=True)

    st.subheader("Fleet overview")
    rows = []
    for r in order:
        v = df[r.channel].to_numpy(dtype=float)
        row = {"Site": names[r.channel], "Meter": r.channel, "Status": STATUS_LABEL[status[r.channel]],
               "Last 48 h": [float(x) for x in v[-max(2, int(48 / step_h)):]]}
        if money:
            this, _, pct = week_over_week(v, period, unit)
            row.update({
                "This week": format_energy(float(to_kwh(np.array([this]), period, UNITS[0])[0])),
                "vs last week": pct,
                "Monthly bill": format_money(cost_summary(v, period, tariff, unit).monthly_cost),
                "Wastage": r.wastage_score if r.wastage_score is not None else np.nan,
            })
        else:
            row.update({"Mean": r.mean, "Peak": r.peak})
        row["Last alarm"] = _ago(_hours_since(r, len(df), step_h))
        rows.append(row)
    display = pd.DataFrame(rows)
    event = st.dataframe(
        display, hide_index=True, width="stretch", height=min(430, 36 * len(display) + 40),
        on_select="rerun", selection_mode="single-row", key="fleet_table",
        column_config={
            "Site": st.column_config.TextColumn("Site", width="small"),
            "Meter": st.column_config.TextColumn("Meter", width="small"),
            "Status": st.column_config.TextColumn("Status", width="small"),
            "Last 48 h": st.column_config.AreaChartColumn("Last 48 h", width="medium"),
            "This week": st.column_config.TextColumn("This week", width="small"),
            "vs last week": st.column_config.NumberColumn("vs last week", format="%+.1f%%", width="small"),
            "Monthly bill": st.column_config.TextColumn("Monthly bill", width="small"),
            "Wastage": st.column_config.ProgressColumn("Wastage risk", min_value=0, max_value=100, format="%d",
                                                       width="small"),
            "Mean": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Peak": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Last alarm": st.column_config.TextColumn("Last alarm", width="small"),
        },
    )
    st.caption("Select a site to drill in. Open alert = alarm in the last 48 h; Watch = alarm in the last 7 days or "
               "high wastage risk.")
    if len(channels) > MAX_TABLE_ASSETS:
        st.caption(f"Showing the first {MAX_TABLE_ASSETS} of {len(channels)} meters.")
    site_label = {c: (f"{names[c]}  ·  {c}" if names[c] != c else c) for c in channels}
    label_site = {v: k for k, v in site_label.items()}
    selected = list(getattr(getattr(event, "selection", None), "rows", []) or [])
    if selected:
        st.session_state["focus_asset"] = site_label[order[selected[0]].channel]
    if st.session_state.get("focus_asset") not in label_site:
        st.session_state["focus_asset"] = site_label[order[0].channel]

    st.write("")
    ch = label_site[st.selectbox("Site", [site_label[c] for c in channels], key="focus_asset")]
    values = df[ch].to_numpy(dtype=float)
    scores = online_scores(values, L=L, detector="wavelet")
    default_thr = thresholds.get(ch) if thresholds and ch in thresholds else None
    if default_thr is None or not np.isfinite(default_thr):
        default_thr = default_threshold(scores, min_steps=2 * L)
    if not np.isfinite(default_thr) or default_thr <= 0:
        default_thr = 6.0
    thr_key = f"thr_{label}_{ch}"
    thr = float(st.session_state.get(thr_key, default_thr))
    alerts = detect_alerts(values, L=L, threshold=thr, refractory=refractory_for(period), scores=scores)
    sc = consumption_stats(values)
    try:
        wastage = wastage_indicators(df, ch, period)
    except EnergyDataError:
        wastage = None

    insights, outlook, csum = [], None, None
    if money:
        csum = cost_summary(values, period, tariff, unit)
        try:
            outlook = _latest_outlook(sage_model, assets, df, channels, ch, period, tariff, unit)
        except Exception:  # the outlook is optional; never break the page for it
            outlook = None
        insights = build_insights(df, ch, alerts, wastage, period, tariff, unit, outlook)
        if outlook is not None and limit > 0:
            raw_fc = outlook.raw if outlook.raw is not None else np.array([])
            br = demand_breaches(raw_fc, outlook.times, limit)
            if len(br):
                first = br.iloc[0]
                when = f"{pd.Timestamp(first['when']):%a %d %b %H:%M}" if outlook.times is not None else "soon"
                insights.insert(0, Insight(
                    "high", "Forecast breaches the contracted demand",
                    f"SAGE-TS expects {len(br)} reading(s) above the limit of {limit:,.0f} in the next "
                    f"{outlook.hours:.0f} h, first at {when} (forecast {first['forecast']:,.0f}, "
                    f"{first['over_limit']:,.0f} over).",
                    "Pre-cool or pre-heat earlier, delay flexible loads, or stage large machines so the "
                    "peak stays under the limit and avoids an excess-demand penalty."))
        this_kwh, _, pct = week_over_week(values, period, unit)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Cost, last 7 days", format_money(this_kwh * tariff.price_per_kwh),
                  delta=f"{pct:+.1f}% vs prior week" if np.isfinite(pct) else None, delta_color="inverse",
                  help=f"{format_energy(this_kwh)} at ₹{tariff.price_per_kwh:g}/kWh.")
        m2.metric("Projected monthly bill", format_money(csum.monthly_cost),
                  help=f"Average daily rate over {csum.days:.0f} days, times 30.")
        m3.metric("Avoidable / month", format_money(total_saving(insights)),
                  help="Sum of the estimated savings in the Action Center (stated assumptions).")
        m4.metric(f"Forecast, next {outlook.hours:.0f} h" if outlook else "Forecast",
                  format_money(outlook.cost) if outlook else "n/a",
                  delta=(f"peak {outlook.peak_time:%a %H:%M}" if outlook and outlook.peak_time is not None else None),
                  delta_color="off", help="SAGE-TS forecast after the last reading, priced at the tariff.")
        m5.metric("Carbon, last 7 days", format_co2(this_kwh * tariff.co2_kg_per_kwh),
                  help=f"Grid factor {tariff.co2_kg_per_kwh:g} kg CO₂/kWh.")
    else:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Mean", _fmt(sc["mean"]))
        k2.metric("Peak", _fmt(sc["peak"]))
        k3.metric("Load factor", _fmt(sc["load_factor"]))
        k4.metric("Alarm events", alerts.n_events)
        k5.metric("Last alarm", _ago(_hours_since_events(alerts, len(df), step_h)))

    all_sage = {name: model for model, name in routers.values()}
    bt_models = {sage_name: sage_model, **{n: m for n, m in all_sage.items() if n != sage_name}, **assets.baselines}
    bt_key = f"{label}|{len(df)}|{ch}|{'/'.join(bt_models)}"
    bt_table, bt_resid = _backtest_cached(bt_key, values, bt_models, L, H, 24)

    tab_labels = [":material/task_alt: Action Center", ":material/hub: Hybrid Engine", ":material/show_chart: Trend",
                  ":material/online_prediction: Forecast", ":material/notifications_active: Alerts",
                  ":material/bar_chart: Consumption", ":material/eco: Wastage", ":material/menu_book: Method"]
    action_tab, hybrid_tab, trend_tab, forecast_tab, alerts_tab, report_tab, waste_tab, method_tab = st.tabs(
        tab_labels, default=_tab_from_query(tab_labels))

    with hybrid_tab:
        _intro("How the SAGE-TS forecaster works on this site: which expert (Mamba for calm load, Transformer for "
               "bursts) handled each reading, whether the router follows burstiness, and how every model scores "
               "on this site's own history.",
               "Switch the router in the sidebar to compare the burst-aware and validation-selected models; read "
               "the leaderboard to see which model to trust for this site.")
        _hybrid_engine(df, ch, values, routers, router_label, sage_model, sage_name, assets, bt_table, label)

    with action_tab:
        _intro("A ranked to-do list for the selected site: unusual surges or drops, night-time and always-on "
               "waste, sharp peaks and demand-limit risks, each with the reason and an estimated monthly saving.",
               "Start with the red ACT NOW cards, assign them, then download the report for the facility or "
               "finance team.")
        if not money:
            st.info("The Action Center turns alarms and wastage into actions with a ₹ value. It needs a dated, "
                    "non-negative consumption series: choose the electricity sample or upload a meter CSV. "
                    "The ETTh1 sample is transformer load and oil temperature, not a metered bill.")
        else:
            n_act = sum(i.severity == "high" for i in insights)
            n_rev = sum(i.severity == "medium" for i in insights)
            st.subheader(f"What to do about {ch}")
            st.caption(f"{n_act} to act on now · {n_rev} to review · estimated avoidable cost "
                       f"{format_money(total_saving(insights))} per month. Ranked by urgency.")
            for item in insights:
                st.markdown(_action_card(item, tariff.currency), unsafe_allow_html=True)
            period_text = ""
            if "date" in df.columns:
                d = pd.to_datetime(df["date"])
                period_text = f"{d.iloc[0]:%d %b %Y} – {d.iloc[-1]:%d %b %Y}"
            report = report_markdown(ch, label, csum, insights, tariff, outlook, period_text)
            st.download_button("⬇ Download energy report (Markdown)", report.encode("utf-8"),
                               file_name=f"{ch}_energy_report.md", mime="text/markdown")
            st.caption("Savings use stated assumptions (25% of off-hours load above base is avoidable; the base "
                       "load can drop by 10%). They are estimates to prioritise work, not measured savings.")

    with trend_tab:
        _intro("The full meter history of the selected site with every alarm event shaded.",
               "Look for repeated events at the same time of day or week: they usually point to a schedule or "
               "equipment problem rather than a one-off.")
        st.subheader(f"{names[ch]}  ·  {ch}")
        if source == "Sample electricity (kWh)":
            st.caption("Real hourly consumption from the 321-client electricity benchmark (first 40 days, "
                       "four clients). The forecast checkpoint is trained on ETTh1.")
        elif source == "Sample ETTh1 (load proxy)":
            st.caption("Load and oil-temperature channels from ETTh1. Useful for alerts and routing; "
                       "it is not metered building consumption.")
        _close(plot_series_with_alerts(df, ch, scores, alerts.alarm, alerts.events))
        st.caption(f"{alerts.n_events} events and {int(alerts.alarm.sum())} alarm steps at threshold "
                   f"{alerts.threshold:.2f}. Scores are causal; the first {L - 1} steps have no full window.")

    with forecast_tab:
        _intro("The SAGE-TS forecast for the next 96 hours with an uncertainty band, its cost, carbon and peak "
               "time, and a backtest view of any past window against what actually happened.",
               "Plan flexible loads (pumps, EV charging, batch jobs) away from the peak; set a demand limit under "
               "Billing & limits to see breaches in red.")
        if money and outlook is not None:
            st.subheader(f"Outlook: next {outlook.hours:.0f} hours after the last reading")
            o1, o2, o3, o4 = st.columns(4)
            o1.metric("Expected energy", format_energy(outlook.kwh))
            o2.metric("Expected cost", format_money(outlook.cost))
            o3.metric("Expected carbon", format_co2(outlook.co2_kg))
            o4.metric("Peak demand at", f"{outlook.peak_time:%a %H:%M}" if outlook.peak_time is not None else "n/a",
                      help=f"Forecast peak {outlook.peak_kwh:,.0f} kWh in one reading.")
            lo, hi = prediction_band(outlook.raw, bt_resid.get(sage_name))
            _close(plot_outlook(df, ch, outlook.raw, np.clip(lo, 0, None), hi, outlook.times,
                                history=min(len(df), 7 * 24), limit=limit if limit > 0 else None))
            st.caption("The band is the 10th–90th percentile of this model's own backtest errors on this asset "
                       "(rolling windows, no look-ahead). Use the peak time to schedule flexible loads (pumps, "
                       "EV charging, batch jobs) away from it. Below: test any past window against what "
                       "actually happened.")
            st.divider()
        last, has_truth = max_start(len(df), L, H)
        start = st.slider("Window start (row)", 0, last, last) if last > 0 else 0
        others = {n: m for n, m in all_sage.items() if n != sage_name}
        res = run_window(sage_model, {**others, **assets.baselines}, df[channels].to_numpy(dtype=float), start, L, H)
        names = list(res.forecasts)
        when = f" ({pd.to_datetime(df['date']).iloc[start]} to {pd.to_datetime(df['date']).iloc[start + L - 1]})" \
            if "date" in df.columns else ""
        st.subheader(f"{ch}, rows {start}-{start + L - 1}{when}")
        _close(plot_forecast(res, channels.index(ch), channels, names))
        if not has_truth:
            st.info(f"Only {len(df)} rows: the forecast is shown without truth ({L + H} rows are needed).")
        st.subheader("Burstiness and routing gates")
        mc = assets.meta["model_cfg"]
        _close(plot_window_diagnostics(res, channels.index(ch), mc["patch_len"], mc["stride"]))
        table = _error_table(res)
        if not table.empty:
            st.subheader("Window error (raw units, all channels)")
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"model": "Model", "MSE": st.column_config.NumberColumn(format="%.4f"),
                                        "MAE": st.column_config.NumberColumn(format="%.4f")})
            st.caption("One window: anecdotal. The project reports test metrics on the normalised scale.")

    with alerts_tab:
        _intro("The causal burstiness score of every reading (it uses only past data) against the alarm "
               "threshold, and the list of alarm events with start, end and strength.",
               "Raise the sensitivity slider to get fewer, stronger alarms; lower it to catch smaller changes.")
        a1, a2 = st.columns([3, 1])
        with a1:
            st.subheader("Burstiness score and alarm events")
        with a2:
            st.slider("Alarm sensitivity (threshold)", 1.0, max(30.0, 2 * default_thr), float(default_thr), 0.5,
                      key=thr_key, help="Lower = more sensitive. Default: 99th percentile of the leading "
                                        "calibration period (training 99th percentile for the ETTh1 sample).")
        _close(plot_scores(scores, alerts.threshold, alerts.alarm, df))
        table = alert_report(df, alerts)
        if table.empty:
            st.success("No alarm event at this threshold. Lower the threshold above to see more.")
        else:
            st.dataframe(
                table, hide_index=True, width="stretch",
                column_config={
                    "from": st.column_config.DatetimeColumn("From", format="YYYY-MM-DD HH:mm"),
                    "to": st.column_config.DatetimeColumn("To", format="YYYY-MM-DD HH:mm"),
                    "start": None, "end": None,
                    "steps": st.column_config.NumberColumn("Steps", format="%d"),
                    "peak_score": st.column_config.NumberColumn("Peak score", format="%.2f"),
                })
            st.caption(f"Event = alarm steps no more than one day apart. The first {L - 1} steps are not scored.")

    with report_tab:
        _intro("Load statistics, totals per day and the average weekday vs weekend profile by hour.",
               "Compare the weekday and weekend curves: a high weekend or night curve is energy used when nobody "
               "is there. Download the CSV for billing checks.")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Average load", _fmt(sc["mean"]))
        p2.metric("Peak load", _fmt(sc["peak"]))
        p3.metric("Base load (5th pct)", _fmt(sc["base"]))
        p4.metric("Load factor", _fmt(sc["load_factor"]), help="Average / peak. Higher = flatter, cheaper profile.")
        if "date" not in df.columns:
            st.info("Upload a CSV with a date column to get daily totals and an hourly profile.")
        else:
            report = consumption_report(df, ch, period)
            st.subheader("Totals per bucket")
            _close(plot_daily(report, ch))
            shown = report.copy()
            shown["date"] = pd.to_datetime(shown["date"]).dt.date
            st.dataframe(
                shown, hide_index=True, width="stretch",
                column_config={"date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                               "total": st.column_config.NumberColumn("Total", format="%.2f"),
                               "mean": st.column_config.NumberColumn("Mean", format="%.2f"),
                               "peak": st.column_config.NumberColumn("Peak", format="%.2f")})
            st.download_button("Download report CSV", report.to_csv(index=False).encode(),
                               file_name=f"{ch}_report.csv", mime="text/csv")
            if period is not None and period <= pd.Timedelta(days=1):
                st.subheader("Mean by hour of day")
                _close(plot_profile(demand_profile(df, ch), ch))
            else:
                st.info("Hourly profile needs sub-daily data.")
            st.caption("If the values are kW and the sampling is hourly, a daily total is kWh.")

    with waste_tab:
        _intro("A 0–100 wastage risk built from three ratios: off-hours vs working-hours load, always-on base load "
               "vs average, and peak vs average.",
               "The bar that is fullest is where to look first; the Action Center turns it into an action and a ₹ "
               "estimate.")
        if wastage is None:
            st.info("Wastage indicators need a date column to know working hours.")
        elif wastage.level == "not available":
            st.warning("Wastage indicators are not available for this series.")
            for note in wastage.notes:
                st.caption(note)
        else:
            w1, w2, w3, w4 = st.columns(4)
            w1.metric("Wastage", f"{wastage.score}/100")
            w1.caption(f"Level: {wastage.level}")
            w2.metric("Off-hours ratio", _fmt(wastage.off_hours_ratio))
            w3.metric("Base-load ratio", _fmt(wastage.base_load_ratio))
            w4.metric("Peak / mean", _fmt(wastage.peak_to_mean))
            st.write("")
            for col, (key, title) in zip(st.columns(3), [
                ("off_hours", "Off-hours load"), ("base_load", "Base load"), ("peakiness", "Peakiness"),
            ]):
                with col:
                    st.caption(title)
                    st.progress(wastage.components[key])
                    st.markdown(f'<div class="small">{wastage.components[key]:.2f} / 1</div>', unsafe_allow_html=True)
            st.metric("Off-hours load above base", f"{wastage.off_hours_excess:.2f}",
                      help="Sum of the load above the 5th percentile outside working hours, in series units per step.")
            for note in wastage.notes:
                st.caption(note)

    with method_tab:
        _intro("How every number on this dashboard is computed, which data and models are used, and the honest "
               "limits.", "Use it to answer 'where does this number come from?' during a review.")
        st.markdown(METHOD)

    st.markdown('<div class="footer">SAGE-TS research prototype · runs offline on CPU · your data stays on this machine.</div>',
                unsafe_allow_html=True)


main()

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
    plot_daily, plot_forecast, plot_profile, plot_scores, plot_series_with_alerts, plot_window_diagnostics,
    set_theme as set_plot_theme,
)
from sage.utils.anomaly import online_scores  # noqa: E402
from sage.utils.plotting import apply_style, plt  # noqa: E402

ELECTRICITY_SAMPLE = Path(__file__).resolve().parent / "assets" / "electricity_sample.csv"
MAX_TABLE_ASSETS = 24
STATUS_PRIORITY = {"Alert": 0, "Watch": 1, "Normal": 2}
STATUS_LABEL = {"Alert": "🔴 Alert", "Watch": "🟠 Watch", "Normal": "🟢 Normal"}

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
[data-testid="stAppDeployButton"] { display: none; }
.block-container { padding-top: 4.5rem; padding-bottom: 2.4rem; max-width: 1500px; color: @TEXT@; }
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
        st.markdown('<div class="brand"><span class="brand-dot"></span> SAGE-TS</div>', unsafe_allow_html=True)
        st.markdown('<div class="small">Energy intelligence</div>', unsafe_allow_html=True)
        st.write("")
        st.markdown("#### Data source")
        sources = ["Sample ETTh1 (load proxy)"]
        if ELECTRICITY_SAMPLE.exists():
            sources.append("Sample electricity (kWh)")
        sources.append("Upload meter CSV")
        source = st.radio("Source", sources, label_visibility="collapsed")
        upload = st.file_uploader("CSV: optional date column, then numeric channels", type=["csv"]) \
            if source == "Upload meter CSV" else None

    df, label = _source_data(assets, source, upload)
    channels = [c for c in df.columns if c != "date"]
    period = infer_period(df)
    thresholds = assets.thresholds if source == "Sample ETTh1 (load proxy)" else None

    with st.sidebar:
        st.divider()
        st.markdown("#### Dataset")
        st.markdown(f"**{label}**")
        st.markdown(f'<div class="small">{len(df):,} rows · {frequency_label(period)} · {len(channels)} channels</div>',
                    unsafe_allow_html=True)
        if "date" in df.columns:
            span = f"{pd.to_datetime(df['date']).iloc[0]:%d %b %Y} – {pd.to_datetime(df['date']).iloc[-1]:%d %b %Y}"
            st.markdown(f'<div class="small">{span}</div>', unsafe_allow_html=True)
        st.divider()
        st.markdown("#### Model")
        st.markdown(f"**sage_{assets.meta['router']}**")
        st.markdown(f'<div class="small">{assets.meta["dataset"]} · lookback {L} · horizon {H}</div>',
                    unsafe_allow_html=True)
        with st.expander("How it works"):
            st.markdown("Each patch mixes Mamba and Transformer experts. The causal wavelet score "
                        "uses the lookback only and drives the anomaly flag; this checkpoint's "
                        "learned-balanced gate is learned and may not align with that score. "
                        "Open the Method tab for the full explanation.")
        st.markdown(f'<div class="theme-note">{"Dark" if dark else "Light"} theme · switch it in the ⋮ menu → Theme</div>',
                    unsafe_allow_html=True)

    summaries = summarize_channels(df, L, thresholds=thresholds, period=period, max_channels=MAX_TABLE_ASSETS)
    order = sorted(summaries, key=lambda r: (STATUS_PRIORITY[r.status], -r.alarms, -(r.wastage_score or 0)))
    n_alert = sum(r.status == "Alert" for r in order)
    n_watch = sum(r.status == "Watch" for r in order)
    n_normal = sum(r.status == "Normal" for r in order)

    st.markdown("""
    <div class="hero">
      <div class="eyebrow">SAGE-TS · Energy intelligence</div>
      <h1>Energy Monitor</h1>
      <p>Forecast demand, catch abnormal consumption, and find avoidable baseload.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(
        f'<div class="statusbar">'
        f'<span class="pill neutral">● {len(order)} assets scanned</span>'
        f'<span class="pill bad">● {n_alert} alert</span>'
        f'<span class="pill warn">● {n_watch} watch</span>'
        f'<span class="pill ok">● {n_normal} normal</span>'
        f'</div>', unsafe_allow_html=True)

    st.subheader("Fleet overview")
    st.caption("Click a row to focus the charts below. Status uses each asset's own alarm threshold; "
               "the slider further down applies to the focused asset.")
    display = pd.DataFrame([
        {
            "Asset": r.channel,
            "Status": STATUS_LABEL[r.status],
            "Recent": r.recent,
            "Mean": r.mean,
            "Peak": r.peak,
            "Wastage": r.wastage_score if r.wastage_score is not None else np.nan,
            "Alarms": r.alarms,
            "Load factor": r.load_factor,
        }
        for r in order
    ])
    event = st.dataframe(
        display, hide_index=True, width="stretch", height=min(430, 36 * len(display) + 40),
        on_select="rerun", selection_mode="single-row", key="fleet_table",
        column_config={
            "Asset": st.column_config.TextColumn("Asset", width="small"),
            "Status": st.column_config.TextColumn("Status", width="small"),
            "Recent": st.column_config.LineChartColumn("Recent", width="small"),
            "Mean": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Peak": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Wastage": st.column_config.ProgressColumn("Wastage /100", min_value=0, max_value=100, format="%d",
                                                       width="small"),
            "Alarms": st.column_config.NumberColumn(format="%d", width="small"),
            "Load factor": st.column_config.NumberColumn(format="%.2f", width="small"),
        },
    )
    if len(channels) > MAX_TABLE_ASSETS:
        st.caption(f"Showing the first {MAX_TABLE_ASSETS} of {len(channels)} assets in the table.")
    selected = list(getattr(getattr(event, "selection", None), "rows", []) or [])
    if selected:
        st.session_state["focus_asset"] = order[selected[0]].channel
    if st.session_state.get("focus_asset") not in channels:
        st.session_state["focus_asset"] = order[0].channel

    st.divider()
    c1, c2 = st.columns([2, 1])
    with c1:
        ch = st.selectbox("Focus asset", channels, key="focus_asset")
    values = df[ch].to_numpy(dtype=float)
    scores = online_scores(values, L=L, detector="wavelet")
    default_thr = thresholds.get(ch) if thresholds and ch in thresholds else None
    if default_thr is None or not np.isfinite(default_thr):
        default_thr = default_threshold(scores, min_steps=2 * L)
    if not np.isfinite(default_thr) or default_thr <= 0:
        default_thr = 6.0
    with c2:
        thr = st.slider("Alert threshold", 1.0, max(30.0, 2 * default_thr), float(default_thr), 0.5,
                        key=f"thr_{ch}", help="Default: 99th percentile of the leading calibration period, "
                                             "or the training 99th percentile for the ETTh1 sample.")
    alerts = detect_alerts(values, L=L, threshold=thr, refractory=refractory_for(period), scores=scores)
    sc = consumption_stats(values)
    try:
        wastage = wastage_indicators(df, ch, period)
    except EnergyDataError:
        wastage = None

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Mean load", _fmt(sc["mean"]))
    k2.metric("Peak", _fmt(sc["peak"]))
    k3.metric("Load factor", _fmt(sc["load_factor"]))
    k4.metric("Alarm events", alerts.n_events)
    if wastage is not None and wastage.level != "not available":
        k5.metric("Wastage", f"{wastage.score}/100")
        k5.caption(f"Level: {wastage.level}")
    else:
        k5.metric("Wastage", "n/a")

    trend_tab, forecast_tab, alerts_tab, report_tab, waste_tab, method_tab = st.tabs(
        ["Trend", "Forecast", "Alerts", "Consumption", "Wastage", "Method"]
    )

    with trend_tab:
        st.subheader(f"{ch}")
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
        last, has_truth = max_start(len(df), L, H)
        start = st.slider("Window start (row)", 0, last, last) if last > 0 else 0
        res = run_window(assets.sage, assets.baselines, df[channels].to_numpy(dtype=float), start, L, H)
        names = [f"sage_{assets.meta['router']}"] + list(assets.baselines)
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
        st.subheader("Burstiness score and alarm events")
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
        st.markdown(METHOD)

    st.markdown('<div class="footer">SAGE-TS research prototype · runs offline on CPU · your data stays on this machine.</div>',
                unsafe_allow_html=True)


main()

"""SAGE-TS demo: forecast, burstiness and routing gates for an ETTh1 window. Runs offline on CPU.

    streamlit run app/streamlit_app.py

Needs the files in app/assets (see scripts/export_demo_assets.py and app/app_config.yaml).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `sage` and `app` import without pip -e

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from app.demo_core import (  # noqa: E402
    Assets, DemoInputError, DemoResult, flag_steps, load_assets, max_start, parse_csv, run_window, scores, to_raw,
)
from sage.utils.analysis import patch_edges  # noqa: E402
from sage.utils.plotting import ACCENT, GRID, INK, MODEL_COLORS, SERIES_BLUE, apply_style, plt  # noqa: E402

GATE_HELP = """
**What is the gate?**
Each input patch (16 steps) is processed by two experts: a **Mamba** expert (cheap, smooth, good on calm
stretches) and a **Transformer** expert (attention, good on bursty stretches). The gate **g** in [0, 1]
mixes them per patch and per layer: **g near 0 = Mamba, g near 1 = Transformer**.

The checkpoint uses a **learned-balanced router**. The causal wavelet burstiness score is computed
from the input window only (never the future), but the learned gate is not guaranteed to follow it.
The score drives the separate anomaly flag.

The same score can flag **anomalies**: steps whose score exceeds a threshold. The default threshold is the
99th percentile of scores on the *training* data. This is a qualitative demo, not a benchmark.
"""


@st.cache_resource(show_spinner="Loading model...")
def get_assets() -> Assets:
    """Load checkpoints once per server process."""
    return load_assets()


def plot_forecast(assets: Assets, res: DemoResult, ch: int, flags: np.ndarray, show: list[str]):
    """Lookback (flagged steps in red), truth and forecasts for one channel, in raw units."""
    L, H = assets.L, assets.H
    fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    x = to_raw(assets, res.x[:, ch], ch)
    ax.plot(np.arange(L), x, color=SERIES_BLUE, lw=1.6, label="input (lookback)")
    ax.scatter(np.flatnonzero(flags), x[flags], color=ACCENT, s=42, zorder=3, label="flagged (burstiness > threshold)")
    t = np.arange(L, L + H)
    if res.truth is not None:
        ax.plot(t, to_raw(assets, res.truth[:, ch], ch), color=INK, lw=1.8, label="truth")
    for name in show:
        ax.plot(t, to_raw(assets, res.forecasts[name][:, ch], ch), color=MODEL_COLORS.get(name, "#888"), lw=1.6, label=name)
    ax.axvline(L - 0.5, color=GRID, lw=1)
    ax.set_xlabel("step from window start (forecast starts at the vertical line)")
    ax.set_ylabel(f"{assets.columns[ch]} (raw units)")
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    return fig


def plot_strips(assets: Assets, res: DemoResult, ch: int, flags: np.ndarray):
    """Per-patch burstiness, flagged steps and per-layer gate heat strips aligned to the input window."""
    L = assets.L
    mc = assets.meta["model_cfg"]
    edges = patch_edges(L, mc["patch_len"], mc["stride"])
    n_layers = res.gates.shape[0]
    fig, axes = plt.subplots(2 + n_layers, 1, figsize=(11, 1.0 * (2 + n_layers) + 0.9), sharex=True, constrained_layout=True)
    b = axes[0].pcolormesh(edges, [0, 1], np.log1p(res.burstiness[ch])[None], cmap="magma", vmin=0)
    axes[0].set_ylabel("burstiness", rotation=0, ha="right", va="center")
    axes[1].pcolormesh(np.arange(L + 1), [0, 1], flags[None].astype(float), cmap="Reds", vmin=0, vmax=1)
    axes[1].set_ylabel("flagged", rotation=0, ha="right", va="center")
    for l in range(n_layers):
        g = axes[2 + l].pcolormesh(edges, [0, 1], res.gates[l, ch][None], cmap="viridis", vmin=0, vmax=1)
        axes[2 + l].set_ylabel(f"gate L{l + 1}", rotation=0, ha="right", va="center")
    for ax in axes:
        ax.set_yticks([])
        ax.grid(False)
    axes[0].set_xlim(0, L)
    axes[-1].set_xlabel("step in the input window (one cell per patch)")
    fig.colorbar(b, ax=axes[0], label="log(1+score)", pad=0.01)
    fig.colorbar(g, ax=axes[2:], label="g: 0 Mamba, 1 Transformer", pad=0.01)
    return fig


def main() -> None:
    """Build the page."""
    apply_style()
    plt.rcParams["axes.grid"] = True
    st.set_page_config(page_title="SAGE-TS demo", layout="wide")
    st.title("SAGE-TS: burstiness-routed forecasting")
    try:
        assets = get_assets()
    except (FileNotFoundError, ValueError) as e:
        st.error(f"Cannot load the demo assets: {e}")
        st.stop()
    L, H = assets.L, assets.H

    with st.sidebar:
        st.markdown(GATE_HELP)
        st.divider()
        source = st.radio("Data", ["Sample ETTh1 window", "Upload CSV"])
        upload = st.file_uploader("ETT-format CSV", type=["csv"]) if source == "Upload CSV" else None

    if source == "Upload CSV":
        if upload is None:
            st.info(f"Upload a CSV with columns {', '.join(assets.columns)} (and optionally date), at least {L} rows "
                    f"({L + H} to also see the ground truth).")
            st.stop()
        try:
            df = parse_csv(upload, assets.columns, L)
        except DemoInputError as e:
            st.error(str(e))
            st.stop()
    else:
        df = assets.sample
    raw = df[assets.columns].to_numpy(dtype=float)
    last, has_truth = max_start(len(raw), L, H)
    for note in assets.baseline_notes:
        st.warning(note)

    with st.sidebar:
        ch = st.selectbox("Channel", range(len(assets.columns)), index=len(assets.columns) - 1,
                          format_func=lambda i: assets.columns[i])
        start = st.slider("Window start (row)", 0, last, 0) if last > 0 else 0
        default_thr = float(assets.thresholds.get(assets.columns[ch], 10.0))
        thr = st.slider("Anomaly threshold (burstiness score)", 1.0, max(30.0, 2 * default_thr), default_thr, 0.5,
                        key=f"thr_{ch}", help="Default: 99th percentile of the training-set scores for this channel.")
        show_base = st.checkbox("Show baselines", value=bool(assets.baselines), disabled=not assets.baselines,
                                help="Needs mamba_only / transformer_only checkpoints in app/assets.")
    if not has_truth:
        st.info(f"Only {len(raw)} rows: forecast shown without ground truth ({L + H} rows needed for truth).")

    res = run_window(assets, raw, start)
    flags = flag_steps(res.x[:, ch], thr)
    names = [assets.sage_label] + (list(assets.baselines) if show_base else [])
    when = f" ({df['date'].iloc[start]} to {df['date'].iloc[start + L - 1]})" if "date" in df.columns else ""
    st.subheader(f"Forecast, {assets.columns[ch]}, rows {start}-{start + L - 1}{when}")
    st.pyplot(plot_forecast(assets, res, ch, flags, names))
    st.subheader("Burstiness and gates (per patch, per layer)")
    st.pyplot(plot_strips(assets, res, ch, flags))
    st.caption(f"{int(flags.sum())} of {L} steps flagged at threshold {thr:.1f}. Qualitative demo, not a benchmark.")
    sc = scores(res)
    if not sc.empty:
        st.subheader("Window error (normalised scale, all channels)")
        st.dataframe(sc[sc["model"].isin(names)].set_index("model").style.format("{:.4f}"))


main()

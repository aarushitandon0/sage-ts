"""Figures from trained checkpoints and results.csv (300 dpi PNGs in ``--out-dir``).

Checkpoints are run directories (or ``best.pt`` files) written by ``run_grid.py`` / ``train.py``; the
dataset, L, H and model config are read from the ``meta.json`` / ``metrics.json`` next to them.

    heatmap.png            input, per-patch burstiness and per-layer gates for one ETTh1 test window
    routing_fraction.png   fraction of patches with g>0.5 per dataset and layer (test split)
    forecast_examples.png  truth vs mamba_only / transformer_only / sage_ts on the 3 burstiest windows
    ablation_bar.png       test MSE per model variant per dataset (from results.csv)
    anomaly_demo.png       qualitative demo of the burstiness anomaly flag (not a benchmark)

Usage:
    python experiments/make_figures.py --sage-ckpt results/ckpt/ETTh1_sage_learned_L96_H96_s0 \\
        --mamba-ckpt results/ckpt/ETTh1_mamba_only_L96_H96_s0 \\
        --transformer-ckpt results/ckpt/ETTh1_transformer_only_L96_H96_s0 \\
        [--sage-ckpt-ettm1 results/ckpt/ETTm1_sage_learned_L96_H96_s0]
Figures whose inputs are missing are skipped with a message.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sage.data.ett import ETTDataset
from sage.models.wavelet import burstiness_per_step
from sage.utils.analysis import forecast, patch_edges, sage_aux, step_burstiness, train_threshold
from sage.utils.checkpoint import load_run_model
from sage.utils.plotting import ACCENT, GRID, INK, INK_2, MODEL_COLORS, SERIES_BLUE, apply_style, plt, save
from sage.utils.seed import resolve_device

DPI = 300
NAMES = {
    "dlinear": "DLinear", "mamba_only": "Mamba-only", "transformer_only": "Transformer-only",
    "sage_learned": "SAGE-TS (learned)", "sage_wavelet_only": "SAGE-TS (wavelet-only)",
    "sage_length_based": "SAGE-TS (length-based)", "sage_random": "SAGE-TS (random)",
    "sage_wavelet_calibrated": "SAGE-TS (wavelet, calibrated)", "sage_wavelet_prior": "SAGE-TS (wavelet prior)",
}
ORDER = list(NAMES)


def style() -> None:
    """Shared style with figure-text sizes >= 11 pt and 300 dpi output."""
    apply_style()
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
        "legend.fontsize": 11, "figure.titlesize": 14, "savefig.dpi": DPI,
    })


def label_of(meta: dict) -> str:
    """``mamba_only`` / ``transformer_only`` / ``sage_<router>`` from run metadata."""
    return f"sage_{meta['router']}" if meta["model"] == "sage_ts" else meta["model"]


def test_data(meta: dict) -> np.ndarray:
    """Scaled test-split rows (train-only scaler) of the run's dataset, shape (rows, C)."""
    return ETTDataset(meta["dataset"], "test", meta["L"], meta["H"], max_rows=meta.get("max_rows")).data


def windows(data: np.ndarray, idx: np.ndarray, L: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Stack lookback (n, L, C) and horizon (n, H, C) windows starting at rows ``idx``."""
    return (np.stack([data[i : i + L] for i in idx]), np.stack([data[i + L : i + L + H] for i in idx]))


def window_scores(series: np.ndarray, L: int, H: int) -> np.ndarray:
    """Max per-step burstiness of every lookback window of one channel (only lookbacks are scored)."""
    n = len(series) - L - H + 1
    w = torch.as_tensor(series, dtype=torch.float32).unfold(0, L, 1)[:n]  # (n, L)
    z = (w - w.mean(1, keepdim=True)) / torch.sqrt(w.var(1, unbiased=False, keepdim=True) + 1e-5)
    return burstiness_per_step(z).amax(1).numpy()


def pick_windows(scores: np.ndarray, k: int, min_gap: int) -> list[int]:
    """Indices of the ``k`` highest-scoring windows, at least ``min_gap`` rows apart.

    If a short split cannot fit ``k`` windows that far apart, the gap is halved until it can.
    """
    while True:
        chosen: list[int] = []
        for i in np.argsort(-scores):
            if all(abs(int(i) - j) >= min_gap for j in chosen):
                chosen.append(int(i))
            if len(chosen) == k:
                return chosen
        if min_gap <= 1:
            return chosen
        min_gap //= 2


# ---------------------------------------------------------------------------- figures
def fig_heatmap(model, meta, dev, channel: int, window: int | None, out: Path) -> None:
    """Input series, per-patch burstiness strip and per-layer gate strips for one test window/channel."""
    data = test_data(meta)
    L, H = meta["L"], meta["H"]
    if window is None:  # default: the window whose spike is most extreme, so the alignment is visible
        window = int(np.argmax(window_scores(data[:, channel], L, H)))
    x, _ = windows(data, np.array([window]), L, H)
    _, aux = sage_aux(model, x, dev)
    b, gates = aux["burstiness"][0, channel], aux["gates"][:, 0, channel]  # (N,), (layers, N)
    edges = patch_edges(L, meta["model_cfg"]["patch_len"], meta["model_cfg"]["stride"])
    n_layers = gates.shape[0]
    fig, axes = plt.subplots(2 + n_layers, 1, figsize=(11, 4.2 + 1.1 * (1 + n_layers)), sharex=True,
                             gridspec_kw={"height_ratios": [3.2, 1] + [1] * n_layers}, constrained_layout=True)
    axes[0].plot(np.arange(L), x[0, :, channel], color=SERIES_BLUE, lw=1.6)
    axes[0].set_ylabel("input (normalised)")
    axes[0].set_title(f"{meta['dataset']} test window {window}, channel {channel}: burstiness and gate values")
    b_im = axes[1].pcolormesh(edges, [0, 1], np.log1p(b)[None], cmap="magma", vmin=0)
    axes[1].set_ylabel("burstiness", rotation=0, ha="right", va="center")
    for l in range(n_layers):
        g_im = axes[2 + l].pcolormesh(edges, [0, 1], gates[l][None], cmap="viridis", vmin=0, vmax=1)
        axes[2 + l].set_ylabel(f"gate, layer {l + 1}", rotation=0, ha="right", va="center")
    for ax in axes[1:]:
        ax.set_yticks([])
        ax.grid(False)
    axes[-1].set_xlabel("time step in lookback window (one cell per patch; gate g: 0 = Mamba, 1 = Transformer)")
    axes[0].set_xlim(0, L)
    fig.colorbar(b_im, ax=axes[1], label="log(1+b)", pad=0.01)
    fig.colorbar(g_im, ax=axes[2:], label="gate g", pad=0.01)
    save(fig, out / "heatmap.png")


def routing_fraction(model, meta, dev, max_windows: int = 600) -> np.ndarray:
    """Per-layer fraction of patches with g > 0.5 over (a stride-subsample of) the test windows, all channels."""
    data = test_data(meta)
    n = len(data) - meta["L"] - meta["H"] + 1
    idx = np.unique(np.linspace(0, n - 1, min(n, max_windows)).astype(int))
    fr = []
    for chunk in np.array_split(idx, max(1, len(idx) // 64)):
        x, _ = windows(data, chunk, meta["L"], meta["H"])
        _, aux = sage_aux(model, x, dev)
        fr.append((aux["gates"] > 0.5).mean(axis=(1, 2, 3)) * len(chunk))
    return np.sum(fr, axis=0) / len(idx)


def fig_routing(runs: dict[str, tuple], dev, out: Path) -> None:
    """Grouped bars: fraction of patches sent to the Transformer per layer, one group per dataset."""
    fr = {ds: routing_fraction(m, meta, dev) for ds, (m, meta) in runs.items()}
    n_layers = len(next(iter(fr.values())))
    fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
    w = 0.8 / len(fr)
    color = MODEL_COLORS["sage_learned"]
    for k, (ds, v) in enumerate(fr.items()):
        xs = np.arange(n_layers) + (k - (len(fr) - 1) / 2) * w
        bars = ax.bar(xs, v, w * 0.92, color=color, alpha=1.0 - 0.45 * k, hatch=["", "//", "..", "xx"][k], edgecolor=INK_2,
                      label=ds)
        ax.bar_label(bars, labels=[f"{x:.2f}" for x in v], padding=2, fontsize=11)
    ax.set_xticks(np.arange(n_layers), [f"layer {i + 1}" for i in range(n_layers)])
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of patches with g > 0.5")
    ax.set_title("Share of patches routed to the Transformer expert (test split)")
    ax.legend(title="dataset", loc="upper right")
    save(fig, out / "routing_fraction.png")


def fig_forecasts(models: dict[str, tuple], meta_ref: dict, dev, channel: int, out: Path) -> None:
    """Truth vs forecasts of the three models on the 3 test windows with the largest burstiness."""
    data = test_data(meta_ref)
    L, H = meta_ref["L"], meta_ref["H"]
    idx = np.array(pick_windows(window_scores(data[:, channel], L, H), 3, L + H))
    x, y = windows(data, idx, L, H)
    preds = {lab: forecast(m, x, dev) for lab, (m, _) in models.items()}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=False, constrained_layout=True)
    show = min(L, 2 * H)
    for k, ax in enumerate(axes):
        ax.plot(np.arange(-show, 0), x[k, -show:, channel], color=INK_2, lw=1.2, alpha=0.7)
        ax.plot(np.arange(H), y[k, :, channel], color=INK, lw=2.0, label="truth")
        for lab, p in preds.items():
            ax.plot(np.arange(H), p[k, :, channel], color=MODEL_COLORS[lab], lw=1.6, label=NAMES[lab])
        ax.axvline(0, color=GRID, lw=1)
        ax.set_title(f"window {idx[k]} (burstiness {window_scores(data[:, channel], L, H)[idx[k]]:.0f})")
        ax.set_xlabel("steps from forecast start")
    axes[0].set_ylabel(f"channel {channel} (normalised)")
    axes[0].legend(loc="best")
    fig.suptitle(f"{meta_ref['dataset']}: forecasts on the 3 most bursty test windows (grey = lookback)")
    save(fig, out / "forecast_examples.png")


def fig_ablation(csv_path: Path, out: Path) -> None:
    """Test MSE per model variant per dataset (mean over seeds, error bar = std), one panel per horizon (L=96)."""
    df = pd.read_csv(csv_path)
    df["router"] = df["router"].fillna("")
    df["label"] = np.where(df["model"] == "sage_ts", "sage_" + df["router"], df["model"])
    df = df[df["L"] == 96]
    Hs, datasets = sorted(df["H"].unique()), sorted(df["dataset"].unique())
    labels = [l for l in ORDER if l in set(df["label"])]
    fig, axes = plt.subplots(1, len(Hs), figsize=(6.5 * len(Hs), 5), sharey=True, constrained_layout=True, squeeze=False)
    w = 0.8 / len(labels)
    for ax, H in zip(axes[0], Hs):
        for k, lab in enumerate(labels):
            g = df[(df["H"] == H) & (df["label"] == lab)].groupby("dataset")["mse"]
            mean, std = g.mean().reindex(datasets), g.std().reindex(datasets).fillna(0)
            ax.bar(np.arange(len(datasets)) + (k - (len(labels) - 1) / 2) * w, mean, w * 0.92,
                   yerr=std, capsize=3, color=MODEL_COLORS[lab], label=NAMES[lab], edgecolor=INK_2, lw=0.6)
        ax.set_xticks(np.arange(len(datasets)), datasets)
        ax.set_title(f"horizon H = {H}")
        ax.set_xlabel("dataset")
    axes[0][0].set_ylabel("test MSE (normalised scale; lower is better)")
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle("Ablation: test MSE per model variant (mean ± std over seeds, L = 96)")
    save(fig, out / "ablation_bar.png")


def fig_anomaly(model, meta, dev, channel: int, n_windows: int, quantile: float, out: Path) -> None:
    """Series with above-threshold burstiness points marked, plus the forecast residual (qualitative only)."""
    data = test_data(meta)
    L, H = meta["L"], meta["H"]
    thr = train_threshold(meta["dataset"], channel, L, quantile, meta.get("max_rows"))  # train split only
    n_windows = min(n_windows, (len(data) - L - H) // H + 1)
    starts = np.arange(n_windows) * H
    x, y = windows(data, starts, L, H)
    pred = forecast(model, x, dev)[:, :, channel]
    series = data[: starts[-1] + L + H, channel]
    flag = np.zeros(len(series), bool)
    for s in starts:  # per-step score inside each lookback window
        flag[s : s + L] |= step_burstiness(data[s : s + L, channel]) > thr
    t_f = (starts[:, None] + L + np.arange(H)[None]).ravel()  # time index of each forecast step
    resid = (y[:, :, channel] - pred).ravel()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1.3]},
                                 constrained_layout=True)
    t = np.arange(len(series))
    a1.plot(t, series, color=SERIES_BLUE, lw=1.2)
    a1.scatter(t[flag], series[flag], s=36, color=ACCENT, zorder=3, label=f"burstiness > train {quantile:g}th pct ({thr:.1f})")
    a1.set_ylabel(f"channel {channel} (normalised)")
    a1.set_title("QUALITATIVE DEMO of the built-in anomaly flag, not a benchmark (no anomaly labels)")
    a1.legend(loc="upper right")
    a2.plot(t_f, resid, color=MODEL_COLORS[label_of(meta)], lw=1.2)
    a2.axhline(0, color=GRID, lw=1)
    ff = flag[t_f]
    a2.scatter(t_f[ff], resid[ff], s=30, color=ACCENT, zorder=3, label="flagged step")
    a2.set_ylabel("forecast residual (truth − forecast)")
    a2.set_xlabel(f"test-split row (first {n_windows} consecutive lookback/forecast windows)")
    a2.legend(loc="upper right")
    save(fig, out / "anomaly_demo.png")


# ---------------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    """CLI arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sage-ckpt", required=True, help="ETTh1 sage_ts run dir or best.pt (used for figs 1, 2, 3, 5)")
    p.add_argument("--sage-ckpt-ettm1", default=None, help="ETTm1 sage_ts run dir (adds a second group to fig 2)")
    p.add_argument("--mamba-ckpt", default=None, help="ETTh1 mamba_only run dir (needed for fig 3)")
    p.add_argument("--transformer-ckpt", default=None, help="ETTh1 transformer_only run dir (needed for fig 3)")
    p.add_argument("--results-csv", default="results/results.csv", help="for fig 4")
    p.add_argument("--out-dir", default="results/figs")
    p.add_argument("--channel", type=int, default=6, help="channel index (default 6 = OT)")
    p.add_argument("--window", type=int, default=None, help="test window for fig 1 (default: burstiest)")
    p.add_argument("--anomaly-windows", type=int, default=24)
    p.add_argument("--anomaly-quantile", type=float, default=99.0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return p.parse_args()


def main() -> None:
    """Write every figure whose inputs are available."""
    args = parse_args()
    dev = resolve_device(args.device)
    out = Path(args.out_dir)
    style()
    sage, meta = load_run_model(args.sage_ckpt, dev)
    if meta["model"] != "sage_ts" or meta["dataset"] != "ETTh1":
        raise SystemExit(f"--sage-ckpt must be an ETTh1 sage_ts run, got {meta['dataset']} {meta['model']}")
    fig_heatmap(sage, meta, dev, args.channel, args.window, out)
    runs = {"ETTh1": (sage, meta)}
    if args.sage_ckpt_ettm1:
        m2, meta2 = load_run_model(args.sage_ckpt_ettm1, dev)
        runs["ETTm1"] = (m2, meta2)
    else:
        print("note: no --sage-ckpt-ettm1, routing_fraction.png shows ETTh1 only")
    fig_routing(runs, dev, out)
    if args.mamba_ckpt and args.transformer_ckpt:
        base = {}
        for path in (args.mamba_ckpt, args.transformer_ckpt):
            m, mt = load_run_model(path, dev)
            if (mt["L"], mt["H"], mt["dataset"]) != (meta["L"], meta["H"], meta["dataset"]):
                raise SystemExit(f"{path}: L/H/dataset differ from the sage checkpoint")
            base[label_of(mt)] = (m, mt)
        fig_forecasts({**base, label_of(meta): (sage, meta)}, meta, dev, args.channel, out)
    else:
        print("skipped forecast_examples.png: needs --mamba-ckpt and --transformer-ckpt")
    if Path(args.results_csv).exists():
        fig_ablation(Path(args.results_csv), out)
    else:
        print(f"skipped ablation_bar.png: {args.results_csv} not found")
    fig_anomaly(sage, meta, dev, args.channel, args.anomaly_windows, args.anomaly_quantile, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()

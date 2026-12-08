"""Labelled anomaly benchmark: does the SAGE-TS burstiness score find real incidents?

Runs every detector in :mod:`sage.utils.anomaly` (wavelet = the SAGE-TS router's score, plus two
classical baselines) on the NAB realKnownCause series. All detectors are causal (trailing window of
length L), calibrate their threshold on the NAB probationary period only (first 15%, never scored), and
are scored with the same event-level metrics against the official NAB anomaly windows.

Outputs (in --out, default results/anomaly):
    nab_results.csv   one row per (series, detector, quantile)
    nab_summary.md    mean over series per detector at the main quantile, plus a quantile sweep
    nab_examples.png  two series with anomaly windows shaded and alarm events of each detector

Usage:
    python scripts/download_data.py --datasets nab
    python experiments/anomaly_benchmark.py [--L 96] [--quantile 99.5]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sage.data.nab import load_nab, nab_names
from sage.utils.anomaly import DETECTORS, alarm_events, event_metrics, online_scores
from sage.utils.plotting import ACCENT, INK_2, MODEL_COLORS, SHADE, apply_style, plt, save

DETECTOR_NAMES = {"wavelet": "SAGE-TS wavelet burstiness", "zscore": "rolling z-score", "diff_mad": "jump / MAD"}
DETECTOR_COLORS = {"wavelet": MODEL_COLORS["sage_learned"], "zscore": MODEL_COLORS["mamba_only"],
                   "diff_mad": MODEL_COLORS["transformer_only"]}
SWEEP = (99.0, 99.5, 99.9)
METRICS = ("recall", "precision", "f1", "fa_per_1k", "pr_auc")


def run(L: int, quantiles: tuple[float, ...], refractory: int, root: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Score every (series, detector, quantile).

    Returns:
        (results table, {series name: {detector: scores}} for plotting).
    """
    rows, cache = [], {}
    for name in nab_names(root):
        s = load_nab(name, root)
        cache[name] = {"series": s}
        for det in DETECTORS:
            scores = online_scores(s.values, L, det)
            cache[name][det] = scores
            for q in quantiles:
                m = event_metrics(scores, s.label, s.windows, s.probation, quantile=q, refractory=refractory)
                rows.append({"series": name, "detector": det, "quantile": q, "n_steps": len(s.values), **m})
    return pd.DataFrame(rows), cache


def summary_markdown(df: pd.DataFrame, main_q: float, L: int, refractory: int) -> str:
    """Mean-over-series table at ``main_q`` (best per column bold) and the F1 / false-alarm sweep."""
    lines = [
        "# NAB realKnownCause anomaly benchmark",
        "",
        f"Causal detectors on a trailing window of L = {L} steps; threshold = {main_q}th percentile of the "
        "probationary period (first 15%, never scored); alarm events merged within "
        f"{refractory} steps. Mean over {df['series'].nunique()} series. "
        "Higher is better except false alarms per 1000 steps.",
        "",
        "| Detector | Window recall | Event precision | Event F1 | False alarms / 1k steps | PR-AUC (per step) |",
        "|---|---|---|---|---|---|",
    ]
    main = df[df["quantile"] == main_q].groupby("detector")[list(METRICS)].mean().reindex(DETECTORS)
    best = {m: (main[m].min() if m == "fa_per_1k" else main[m].max()) for m in METRICS}
    for det, r in main.iterrows():
        cells = [f"**{r[m]:.3f}**" if np.isclose(r[m], best[m]) else f"{r[m]:.3f}" for m in METRICS]
        lines.append(f"| {DETECTOR_NAMES[det]} | " + " | ".join(cells) + " |")
    lines += ["", "## Threshold sweep (mean over series)", "",
              "| Detector | " + " | ".join(f"F1 @ q{q}" for q in sorted(df['quantile'].unique()))
              + " | " + " | ".join(f"FA/1k @ q{q}" for q in sorted(df['quantile'].unique())) + " |",
              "|---|" + "---|" * (2 * df["quantile"].nunique())]
    sweep = df.groupby(["detector", "quantile"])[["f1", "fa_per_1k"]].mean()
    for det in DETECTORS:
        qs = sorted(df["quantile"].unique())
        lines.append(f"| {DETECTOR_NAMES[det]} | " + " | ".join(f"{sweep.loc[(det, q), 'f1']:.3f}" for q in qs)
                     + " | " + " | ".join(f"{sweep.loc[(det, q), 'fa_per_1k']:.2f}" for q in qs) + " |")
    lines += ["", "## Per series (main quantile)", "", "| Series | Detector | Recall | Precision | F1 | FA/1k | Windows | Events |",
              "|---|---|---|---|---|---|---|---|"]
    for r in df[df["quantile"] == main_q].itertuples():
        lines.append(f"| {r.series} | {r.detector} | {r.recall:.2f} | {r.precision:.2f} | {r.f1:.2f} | "
                     f"{r.fa_per_1k:.2f} | {r.n_windows} | {r.n_events} |")
    return "\n".join(lines) + "\n"


def plot_examples(cache: dict, names: list[str], main_q: float, refractory: int, out: Path) -> Path:
    """Series with anomaly windows shaded and one row of alarm-event ticks per detector."""
    apply_style()
    fig, axes = plt.subplots(len(names), 1, figsize=(12, 3.6 * len(names)), squeeze=False, layout="constrained")
    for ax, name in zip(axes[:, 0], names):
        s = cache[name]["series"]
        t = np.arange(len(s.values))
        ax.plot(t, s.values, color=INK_2, lw=0.7, label="series")
        for a, b in s.windows:
            ax.axvspan(a, b, color=SHADE, alpha=0.25, lw=0)
        ax.axvspan(0, s.probation, color="#d9d8d1", alpha=0.5, lw=0)
        lo, hi = np.nanmin(s.values), np.nanmax(s.values)
        span = hi - lo or 1.0
        for k, det in enumerate(DETECTORS):
            m = event_metrics(cache[name][det], s.label, s.windows, s.probation, quantile=main_q, refractory=refractory)
            alarm = cache[name][det] > m["threshold"]
            alarm[: s.probation] = False
            ev = alarm_events(alarm, refractory)
            y = lo - (0.12 + 0.1 * k) * span
            ax.scatter(ev, np.full(len(ev), y), marker="|", s=120, color=DETECTOR_COLORS[det],
                       label=f"{DETECTOR_NAMES[det]}\nF1 {m['f1']:.2f}, {len(ev)} alarms")
        ax.set_ylim(lo - 0.45 * span, hi + 0.05 * span)
        ax.set_title(f"NAB {name}: shaded = labelled anomaly window, grey = calibration period")
        ax.set_xlabel("time step")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return save(fig, out)


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--L", type=int, default=96, help="trailing window = forecaster lookback")
    p.add_argument("--quantile", type=float, default=99.5, help="main threshold percentile of the probation scores")
    p.add_argument("--refractory", type=int, default=96)
    p.add_argument("--root", default=None, help="NAB directory (default data/raw/nab)")
    p.add_argument("--out", default="results/anomaly")
    args = p.parse_args()
    quantiles = tuple(sorted(set(SWEEP) | {args.quantile}))
    df, cache = run(args.L, quantiles, args.refractory, args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "nab_results.csv", index=False)
    md = summary_markdown(df, args.quantile, args.L, args.refractory)
    (out / "nab_summary.md").write_text(md, encoding="utf-8")
    examples = [n for n in ("machine_temperature_system_failure", "nyc_taxi") if n in cache] or list(cache)[:2]
    plot_examples(cache, examples, args.quantile, args.refractory, out / "nab_examples.png")
    print(md.split("## Per series")[0])
    print(f"wrote {out / 'nab_results.csv'}, {out / 'nab_summary.md'}, {out / 'nab_examples.png'}")


if __name__ == "__main__":
    main()

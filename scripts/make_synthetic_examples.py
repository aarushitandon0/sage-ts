"""Figure: one test window of each synthetic task (lookback, horizon, spike mask).

Usage: python scripts/make_synthetic_examples.py [--out results/figs/synthetic_examples.png]
"""

from __future__ import annotations

import argparse

import numpy as np

from sage.data.synthetic import SyntheticDataset, echo_only_windows
from sage.utils.plotting import ACCENT, INK, INK_2, SERIES_BLUE, SHADE, apply_style, plt, save

L, H = 512, 96


def shade_mask(ax, t: np.ndarray, mask: np.ndarray, **kw) -> None:
    """Shade contiguous True runs of ``mask`` over time axis ``t``."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    for a, b in zip(np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)):
        ax.axvspan(t[a] - 0.5, t[b - 1] + 0.5, lw=0, **kw)


def main() -> None:
    """Pick one representative window per task and plot it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/figs/synthetic_examples.png")
    args = parser.parse_args()
    apply_style()

    dsA = SyntheticDataset("A", "test", L, H, seed=0, window_stride=4)
    iA = next(i for i in range(len(dsA)) if dsA[i][2].any())
    dsB = SyntheticDataset("B", "test", L, H, seed=0, window_stride=4)
    iB = int(np.flatnonzero(echo_only_windows(dsB))[0])

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), gridspec_kw={"hspace": 0.4})
    for ax, ds, i, title in (
        (axes[0], dsA, iA, "Task A: periodic spikes (next spike is forecastable from the period)"),
        (axes[1], dsB, iB, "Task B: spike echo (a primary in the lookback returns 450 steps later at 0.6x)"),
    ):
        x, y, m = ds[i]
        k, st = ds.index[i]
        t_x = np.arange(-L, 0)
        t_y = np.arange(H)
        ax.plot(t_x, x[:, 0].numpy(), color=SERIES_BLUE, lw=1.0, label="lookback x")
        ax.plot(t_y, y[:, 0].numpy(), color=INK, lw=1.2, label="horizon y")
        shade_mask(ax, t_y, m.numpy(), color=SHADE, alpha=0.3, label="spike mask (+/-3)")
        ax.axvline(0, color=INK_2, lw=0.8, ls="--")
        if ds.task == "B":
            s = ds.series[k]
            for e, src in zip(s.echo_starts, s.echo_sources):
                if st + L <= e < st + L + H:
                    xs = src - (st + L)
                    ax.annotate("", xy=(e - (st + L), 3.4), xytext=(xs, 3.4),
                                arrowprops={"arrowstyle": "->", "color": ACCENT, "lw": 1.0})
                    ax.text((xs + e - st - L) / 2, 3.6, "+450 steps", color=ACCENT, fontsize=8, ha="center")
        ax.set_title(title, loc="left")
        ax.set_xlim(-L, H)
        ax.set_ylabel("value")
    axes[1].set_xlabel("time relative to forecast origin")
    axes[0].legend(loc="upper left", ncols=3)
    out = save(fig, args.out)
    print(f"saved {out} (Task A window {iA}, Task B echo-only window {iB})")


if __name__ == "__main__":
    main()

"""Figure: a calm series with a hidden spike and its per-patch wavelet burstiness.

Usage: python scripts/make_burstiness_demo.py [--out results/figs/burstiness_demo.png]
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from sage.models.patching import num_patches
from sage.models.wavelet import burstiness_per_patch
from sage.utils.plotting import ACCENT, INK_2, SERIES_BLUE, apply_style, plt, save
from sage.utils.seed import set_seed

L, P, S, SPIKE_AT = 512, 16, 8, 300


def main() -> None:
    """Build the demo series, score it, and save the two-panel figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/figs/burstiness_demo.png")
    args = parser.parse_args()
    set_seed(0)
    apply_style()

    t = torch.arange(L, dtype=torch.float32)
    x = 0.5 * torch.sin(2 * math.pi * t / 64) + 0.5 * torch.sin(2 * math.pi * t / 200)
    x = x + 0.05 * torch.randn(L)
    x[SPIKE_AT : SPIKE_AT + 2] += 0.9  # small: about the size of the calm swings
    xn = (x - x.mean()) / x.std()
    score = burstiness_per_patch(xn[None], P, S)[0].numpy()
    starts = np.arange(num_patches(L, P, S)) * S

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    ax1.plot(t.numpy(), xn.numpy(), color=SERIES_BLUE, lw=1.2)
    ax1.axvspan(SPIKE_AT - 1, SPIKE_AT + 3, color=ACCENT, alpha=0.15, lw=0)
    ax1.annotate("hidden spike", (SPIKE_AT + 2, xn[SPIKE_AT + 1].item()), xytext=(SPIKE_AT + 40, 2.4),
                 fontsize=8, color=INK_2, arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.8})
    ax1.set_ylabel("instance-normalised x")
    ax1.set_title("Per-patch wavelet burstiness isolates a small spike", loc="left")

    med = float(np.median(score))
    hot = score > 3 * med
    ax2.bar(starts + P / 2, score, width=S * 0.8, color=np.where(hot, ACCENT, SERIES_BLUE), align="center")
    ax2.axhline(med, color=INK_2, lw=0.8, ls="--")
    ax2.text(L - 4, score.max() * 0.9, f"dashed: median patch = {med:.1f}", fontsize=8, color=INK_2, ha="right")
    ax2.set_ylabel("per-patch score\n(max within patch)")
    ax2.set_xlabel("time step")
    ax2.set_xlim(0, L)
    out = save(fig, args.out)
    top = int(np.argmax(score))
    print(f"saved {out}; max score {score.max():.2f} at patch {top} (steps {starts[top]}-{starts[top] + P - 1}), "
          f"median {np.median(score):.2f}, patches > 3x median: {int(hot.sum())}")


if __name__ == "__main__":
    main()

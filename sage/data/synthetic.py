"""Synthetic forecastable-spike tasks.

Both tasks share a calm base: 0.5*sin(2*pi*t/64 + phi1) + 0.5*sin(2*pi*t/200 + phi2) + N(0, 0.02^2).
Spikes are rectangular pulses (amplitude 4-6, width 2-3 steps) added to the base.

Task A "periodic": a spike every K steps (K ~ U{150..250} per series) with +/-2 step jitter.
Task B "echo": primary spikes at random times (gaps ~ U(500, 900), mean 700) and, for each
primary at s, an echo at exactly s + 450 with 0.6x amplitude and the same width. Gaps > 450 +
width guarantee echoes never overlap the next primary.

Series are split by SERIES (default 40 -> 28/6/6), so no window crosses splits.
The horizon mask marks steps within +/-3 of a periodic spike (A) or an echo (B).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

TASKS = ("A", "B")
SPLITS = ("train", "val", "test")
ECHO_LAG = 450
ECHO_GAIN = 0.6
MASK_PAD = 3


@dataclass
class SyntheticSeries:
    """One generated series.

    Attributes:
        values: (T,) float32 signal.
        target_pulse: (T,) bool, steps covered by a periodic spike (A) or an echo (B).
        primary_pulse: (T,) bool, steps covered by a primary spike (B); equals target_pulse for A.
        spike_starts: start index of every periodic spike (A) or primary spike (B).
        echo_starts: start index of every echo (B only), aligned with the primaries that have one.
        echo_sources: the primary start for each entry in ``echo_starts``.
        spike_component: (T,) float32, the pulses added to the calm base (values - spike_component
            is the calm signal; used for the spike-blind reference forecast).
    """

    values: np.ndarray
    target_pulse: np.ndarray
    primary_pulse: np.ndarray
    spike_starts: list[int]
    echo_starts: list[int]
    echo_sources: list[int]
    spike_component: np.ndarray


def _base(rng: np.random.Generator, T: int) -> np.ndarray:
    t = np.arange(T)
    p1, p2 = rng.uniform(0, 2 * np.pi, size=2)
    return 0.5 * np.sin(2 * np.pi * t / 64 + p1) + 0.5 * np.sin(2 * np.pi * t / 200 + p2) + rng.normal(0, 0.02, T)


def _add_pulse(x: np.ndarray, mask: np.ndarray, start: int, width: int, amp: float) -> None:
    end = min(start + width, len(x))
    x[start:end] += amp
    mask[start:end] = True


def generate_series(task: str, rng: np.random.Generator, T: int = 4000) -> SyntheticSeries:
    """Generate one series for task ``"A"`` or ``"B"``.

    Args:
        task: ``"A"`` (periodic spike) or ``"B"`` (spike echo).
        rng: Numpy generator (all randomness comes from it).
        T: Series length.

    Returns:
        A :class:`SyntheticSeries`.
    """
    base = _base(rng, T)
    x = base.copy()
    target = np.zeros(T, bool)
    primary = np.zeros(T, bool)
    starts: list[int] = []
    echo_starts: list[int] = []
    echo_sources: list[int] = []
    if task == "A":
        K = int(rng.integers(150, 251))
        k0 = int(rng.integers(0, K))
        for nominal in range(k0, T, K):
            s = nominal + int(rng.integers(-2, 3))
            if not 0 <= s < T:
                continue
            _add_pulse(x, target, s, int(rng.integers(2, 4)), float(rng.uniform(4, 6)))
            starts.append(s)
        primary = target.copy()
    elif task == "B":
        s = int(rng.integers(0, 700))
        while s < T:
            w, a = int(rng.integers(2, 4)), float(rng.uniform(4, 6))
            _add_pulse(x, primary, s, w, a)
            starts.append(s)
            e = s + ECHO_LAG
            if e + w <= T:
                _add_pulse(x, target, e, w, ECHO_GAIN * a)
                echo_starts.append(e)
                echo_sources.append(s)
            s += int(rng.uniform(500, 900))
    else:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    x = x.astype(np.float32)
    return SyntheticSeries(x, target, primary, starts, echo_starts, echo_sources, x - base.astype(np.float32))


def dilate(mask: np.ndarray, pad: int = MASK_PAD) -> np.ndarray:
    """Widen every True run of a 1-D bool mask by ``pad`` steps on each side."""
    if pad <= 0:
        return mask.copy()
    kernel = np.ones(2 * pad + 1)
    return np.convolve(mask.astype(float), kernel, mode="same") > 0


def split_series_ids(n_series: int = 40, n_val: int = 6, n_test: int = 6) -> dict[str, list[int]]:
    """Assign series indices to splits: first to train, then val, then test."""
    n_train = n_series - n_val - n_test
    if n_train <= 0:
        raise ValueError("not enough series for train")
    ids = list(range(n_series))
    return {"train": ids[:n_train], "val": ids[n_train : n_train + n_val], "test": ids[n_train + n_val :]}


def generate_task(task: str, seed: int = 0, n_series: int = 40, T: int = 4000) -> list[SyntheticSeries]:
    """Generate all series of a task deterministically from ``seed``."""
    rng = np.random.default_rng([seed, TASKS.index(task)])
    return [generate_series(task, rng, T) for _ in range(n_series)]


class SyntheticDataset(Dataset):
    """Sliding windows over the series of one split.

    ``__getitem__`` returns x (L, 1), y (H, 1) float32 and mask (H,) bool marking horizon
    steps within +/-3 of a periodic spike (A) or an echo (B).

    Args:
        task: ``"A"`` or ``"B"``.
        split: ``"train"``, ``"val"`` or ``"test"``.
        L: Lookback length.
        H: Horizon length.
        seed: Data-generation seed (same seed -> same series in every split).
        n_series: Total number of series (split 70/15/15 as 28/6/6 by default).
        n_val: Series in val.
        n_test: Series in test.
        series_len: Length of each series.
        window_stride: Step between window starts within a series.
    """

    def __init__(
        self,
        task: str,
        split: str,
        L: int = 512,
        H: int = 96,
        seed: int = 0,
        n_series: int = 40,
        n_val: int = 6,
        n_test: int = 6,
        series_len: int = 4000,
        window_stride: int = 1,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.task, self.split, self.L, self.H = task, split, L, H
        all_series = generate_task(task, seed, n_series, series_len)
        self.series_ids = split_series_ids(n_series, n_val, n_test)[split]
        self.series = [all_series[i] for i in self.series_ids]
        self.target_masks = [dilate(s.target_pulse) for s in self.series]
        self.any_spike_masks = [dilate(s.target_pulse | s.primary_pulse) for s in self.series]
        n_per = series_len - L - H + 1
        if n_per <= 0:
            raise ValueError("series_len too short for L + H")
        starts = np.arange(0, n_per, window_stride)
        self.index = np.array([(k, st) for k in range(len(self.series)) for st in starts], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.index)

    def _loc(self, idx: int) -> tuple[int, int]:
        k, st = self.index[idx]
        return int(k), int(st)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k, st = self._loc(idx)
        v = self.series[k].values
        x = torch.from_numpy(v[st : st + self.L].copy()).unsqueeze(-1)
        y = torch.from_numpy(v[st + self.L : st + self.L + self.H].copy()).unsqueeze(-1)
        mask = torch.from_numpy(self.target_masks[k][st + self.L : st + self.L + self.H].copy())
        return x, y, mask

    def calm_mask(self, idx: int) -> np.ndarray:
        """(H,) bool: horizon steps not within +/-3 of ANY spike (primary or echo/periodic)."""
        k, st = self._loc(idx)
        return ~self.any_spike_masks[k][st + self.L : st + self.L + self.H]

    def calm_masks(self) -> np.ndarray:
        """(len, H) bool calm masks for every window."""
        return np.stack([self.calm_mask(i) for i in range(len(self))])

    def spike_blind_forecast(self, idx: int) -> np.ndarray:
        """(H, 1) reference forecast: the true calm signal with every spike removed."""
        k, st = self._loc(idx)
        s = self.series[k]
        sl = slice(st + self.L, st + self.L + self.H)
        return (s.values[sl] - s.spike_component[sl])[:, None]


def echo_only_windows(ds: SyntheticDataset) -> np.ndarray:
    """Flag Task B windows whose horizon holds an echo but no primary spike.

    A window qualifies when (i) at least one echo pulse step lies in the horizon, (ii) no
    primary pulse step lies within +/-3 steps of the horizon, and (iii) the primary that
    caused each such echo lies fully inside the lookback. Error on these windows is
    attributable to remembering the earlier spike, not to an unforecastable new one.

    Returns:
        (len(ds),) bool array.
    """
    if ds.task != "B":
        raise ValueError("echo_only_windows is defined for Task B only")
    flags = np.zeros(len(ds), bool)
    for i in range(len(ds)):
        k, st = ds._loc(i)
        s = ds.series[k]
        h0, h1 = st + ds.L, st + ds.L + ds.H
        if not s.target_pulse[h0:h1].any():
            continue
        if dilate(s.primary_pulse)[h0:h1].any():
            continue
        srcs = [src for e, src in zip(s.echo_starts, s.echo_sources) if h0 - 3 <= e < h1]
        if all(st <= src and src + 3 <= h0 for src in srcs):
            flags[i] = True
    return flags

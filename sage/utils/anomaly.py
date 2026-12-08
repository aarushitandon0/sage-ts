"""Online (streaming) anomaly scores and event-level metrics for labelled series such as NAB.

Every score at time ``t`` uses only the trailing window ``x[t-L+1 .. t]`` (causal, no look-ahead), so a
detector can run live next to the forecaster.

Detectors:
    wavelet   SAGE-TS burstiness: the trailing window is standardised (RevIN) and the per-step causal
              Haar score of its *last* step is reported (exactly the score the router sees).
    zscore    rolling z-score |x_t - mean| / std of the previous L-1 steps (the classical baseline).
    diff_mad  |x_t - x_{t-1}| divided by the median absolute first difference of the previous L-1 steps
              (a robust "sudden jump" detector).

Alarms: score above a threshold calibrated on the unscored probationary period only
(a quantile of its scores). An alarm *event* starts at a crossing; further crossings within
``refractory`` steps belong to the same event.

Event metrics (labels are anomaly windows, as in NAB):
    recall      fraction of anomaly windows (after probation) with at least one alarm step inside
    precision   fraction of alarm events with at least one alarm step inside an anomaly window
    f1          harmonic mean of the two
    fa_per_1k   false alarm events per 1000 scored steps
    pr_auc      threshold-free average precision of the per-step score against the window mask
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from sage.models.wavelet import burstiness_per_step

DETECTORS = ("wavelet", "zscore", "diff_mad")


def _trailing_windows(x: np.ndarray, L: int) -> np.ndarray:
    """(T,) -> (T-L+1, L) view of trailing windows; row i ends at time i+L-1."""
    return np.lib.stride_tricks.sliding_window_view(np.asarray(x, dtype=np.float64), L)


def online_scores(x: np.ndarray, L: int = 96, detector: str = "wavelet", batch: int = 4096) -> np.ndarray:
    """Causal per-step anomaly score.

    Args:
        x: (T,) raw series.
        L: Trailing window length (the model's lookback).
        detector: One of :data:`DETECTORS`.
        batch: Windows scored per torch call (wavelet only).

    Returns:
        (T,) scores; the first ``L-1`` steps (no full window yet) are 0.
    """
    if detector not in DETECTORS:
        raise ValueError(f"unknown detector {detector!r}; choose from {DETECTORS}")
    if len(x) < L:
        raise ValueError(f"series of length {len(x)} is shorter than L={L}")
    w = _trailing_windows(x, L)
    out = np.zeros(len(x))
    if detector == "wavelet":
        scores = []
        for i in range(0, len(w), batch):
            z = torch.tensor(w[i : i + batch], dtype=torch.float32)  # copy: the view is read-only
            z = (z - z.mean(1, keepdim=True)) / torch.sqrt(z.var(1, unbiased=False, keepdim=True) + 1e-5)
            scores.append(burstiness_per_step(z)[:, -1].numpy())
        s = np.concatenate(scores)
    elif detector == "zscore":
        past = w[:, :-1]
        s = np.abs(w[:, -1] - past.mean(1)) / (past.std(1) + 1e-8)
    else:  # diff_mad
        d = np.abs(np.diff(w, axis=1))  # (n, L-1); last column is |x_t - x_{t-1}|
        s = d[:, -1] / (np.median(d[:, :-1], axis=1) + 1e-8)
    out[L - 1 :] = s
    return out


def group_alarms(alarm: np.ndarray, refractory: int) -> list[np.ndarray]:
    """Group alarm steps into events: a crossing within ``refractory`` steps of the previous one joins its event."""
    groups: list[list[int]] = []
    last = -np.inf
    for t in np.flatnonzero(alarm):
        if t - last > refractory:
            groups.append([])
        groups[-1].append(int(t))
        last = t
    return [np.asarray(g, dtype=int) for g in groups]


def alarm_events(alarm: np.ndarray, refractory: int) -> np.ndarray:
    """Indices where an alarm event starts (crossings closer than ``refractory`` steps are merged)."""
    return np.asarray([g[0] for g in group_alarms(alarm, refractory)], dtype=int)


def event_metrics(
    scores: np.ndarray, label: np.ndarray, windows: list[tuple[int, int]], probation: int,
    quantile: float = 99.5, refractory: int = 96,
) -> dict[str, float]:
    """Calibrate a threshold on the probation period and score alarm events against anomaly windows.

    Args:
        scores: (T,) per-step scores (causal).
        label: (T,) bool mask of anomaly windows.
        windows: Inclusive (start, end) index ranges of the anomaly windows.
        probation: Leading steps used only for calibration and never scored.
        quantile: Threshold = this percentile of the probation scores (steps with a full window).
        refractory: Steps after an alarm during which new crossings belong to the same event.

    Returns:
        Dict with threshold, recall, precision, f1, fa_per_1k, pr_auc, n_windows, n_events.
    """
    calib = scores[:probation]
    calib = calib[calib > 0] if (calib > 0).any() else calib
    thr = float(np.percentile(calib, quantile))
    alarm = scores > thr
    alarm[:probation] = False
    events = group_alarms(alarm, refractory)
    steps = np.flatnonzero(alarm)
    scored_windows = [(s, e) for s, e in windows if e >= probation]
    # a window is detected if any alarm step lies inside it; an event is a true positive if any of its
    # steps lies inside a window (so a noisy alarm just before a window cannot swallow the real detection)
    hit = [bool(((steps >= s) & (steps <= e)).any()) for s, e in scored_windows]
    tp_events = int(sum(label[g].any() for g in events))
    recall = float(np.mean(hit)) if scored_windows else float("nan")
    precision = tp_events / len(events) if len(events) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    n_scored = len(scores) - probation
    lab = label[probation:]
    pr_auc = float(average_precision_score(lab, scores[probation:])) if lab.any() and not lab.all() else float("nan")
    return {
        "threshold": thr, "recall": recall, "precision": precision, "f1": f1,
        "fa_per_1k": 1000.0 * (len(events) - tp_events) / max(n_scored, 1), "pr_auc": pr_auc,
        "n_windows": len(scored_windows), "n_events": len(events),
    }

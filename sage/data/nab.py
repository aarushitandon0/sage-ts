"""Numenta Anomaly Benchmark (NAB) loader: univariate real-world series with labelled anomaly windows.

Files live in ``data/raw/nab/`` (``python scripts/download_data.py --datasets nab``): one
``<name>.csv`` per series (columns ``timestamp, value``) and ``combined_windows.json`` holding the
official NAB anomaly windows, keyed ``"<category>/<name>.csv"`` with ``[start, end]`` timestamps.

Only the ``realKnownCause`` category is used: real systems whose anomaly causes are known
(machine failure, AWS misconfiguration, taxi demand during holidays and storms, ...).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sage.data.ett import DATA_ROOT

NAB_ROOT = DATA_ROOT / "nab"
CATEGORY = "realKnownCause"
PROBATION_FRACTION = 0.15  # NAB's probationary period: detectors may calibrate here, it is never scored


@dataclass
class NABSeries:
    """One labelled NAB series.

    Attributes:
        name: File stem, e.g. ``"machine_temperature_system_failure"``.
        timestamps: (T,) datetime64 values.
        values: (T,) float64 values.
        label: (T,) bool, True inside an official anomaly window.
        windows: List of (start_idx, end_idx) inclusive row ranges of the anomaly windows.
        probation: Number of leading rows in the probationary period.
    """

    name: str
    timestamps: np.ndarray
    values: np.ndarray
    label: np.ndarray
    windows: list[tuple[int, int]]
    probation: int


def nab_names(root: str | Path | None = None) -> list[str]:
    """Stems of the downloaded realKnownCause series (sorted)."""
    root = Path(root or NAB_ROOT)
    labels = json.loads((root / "combined_windows.json").read_text())
    return sorted(
        k.split("/")[1][:-4] for k in labels if k.startswith(CATEGORY + "/") and (root / k.split("/")[1]).exists()
    )


def load_nab(name: str, root: str | Path | None = None) -> NABSeries:
    """Load one series and turn its label windows into a per-row mask.

    Args:
        name: File stem (see :func:`nab_names`).
        root: Directory with the csv files and ``combined_windows.json``.

    Returns:
        A :class:`NABSeries`.
    """
    root = Path(root or NAB_ROOT)
    path = root / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python scripts/download_data.py --datasets nab`")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    windows_ts = json.loads((root / "combined_windows.json").read_text())[f"{CATEGORY}/{name}.csv"]
    ts = df["timestamp"].to_numpy()
    label = np.zeros(len(df), dtype=bool)
    windows = []
    for start, end in windows_ts:
        idx = np.flatnonzero((ts >= np.datetime64(pd.Timestamp(start))) & (ts <= np.datetime64(pd.Timestamp(end))))
        if len(idx):
            label[idx[0] : idx[-1] + 1] = True
            windows.append((int(idx[0]), int(idx[-1])))
    return NABSeries(name, ts, df["value"].to_numpy(dtype=np.float64), label, windows,
                     int(len(df) * PROBATION_FRACTION))

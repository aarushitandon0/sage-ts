"""Long-term forecasting benchmarks (ETT family, Weather, Exchange, Electricity, Traffic, ILI).

Every dataset is a CSV with a ``date`` column followed by numeric channels, read from
``data/raw/<name>.csv`` (``python scripts/download_data.py --all`` fetches them).

Split borders follow the standard protocol of the long-term forecasting literature
(Informer / Autoformer / PatchTST / DLinear), so numbers are comparable with published tables:

* ETTh1, ETTh2 (hourly) and ETTm1, ETTm2 (15 min), one "month" = 30*24 rows (x4 for ETTm):
  train [0, 12 m), val [12 m - L, 16 m), test [16 m - L, 20 m).
* All other datasets (Autoformer "custom" split), with ``n`` rows:
  train [0, 0.7 n), val [0.7 n - L, n - 0.2 n), test [n - 0.2 n - L, n).

Val/test start L rows early so their first target window has a full lookback.
A StandardScaler is fit on the train rows only and applied to all splits.

``max_rows`` is for smoke tests only (configs/tiny.yaml): it keeps the first
``max_rows`` rows and places the borders in a 12:4:4 ratio inside them.

The module keeps its historical name (it started as an ETT-only loader); ``ETTDataset`` is an
alias of :class:`ForecastDataset`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class DatasetSpec:
    """Static description of one benchmark.

    Attributes:
        name: File stem in ``data/raw``.
        n_rows: Number of data rows in the standard release (used for the 7:1:2 borders).
        n_channels: Number of numeric channels (all columns except ``date``).
        freq: Sampling interval, informational.
        domain: Short description, informational.
        month: Rows per "month" for the ETT split, or None for the 7:1:2 split.
    """

    name: str
    n_rows: int
    n_channels: int
    freq: str
    domain: str
    month: int | None = None


DATASETS: dict[str, DatasetSpec] = {
    s.name: s
    for s in (
        DatasetSpec("ETTh1", 17420, 7, "1h", "electricity transformer load + oil temperature", 30 * 24),
        DatasetSpec("ETTh2", 17420, 7, "1h", "electricity transformer load + oil temperature", 30 * 24),
        DatasetSpec("ETTm1", 69680, 7, "15min", "electricity transformer load + oil temperature", 4 * 30 * 24),
        DatasetSpec("ETTm2", 69680, 7, "15min", "electricity transformer load + oil temperature", 4 * 30 * 24),
        DatasetSpec("weather", 52696, 21, "10min", "weather station (Jena), 21 meteorological indicators"),
        DatasetSpec("exchange_rate", 7588, 8, "1d", "daily exchange rates of 8 currencies vs USD"),
        DatasetSpec("electricity", 26304, 321, "1h", "electricity consumption of 321 clients"),
        DatasetSpec("traffic", 17544, 862, "1h", "road occupancy of 862 San Francisco freeway sensors"),
        DatasetSpec("national_illness", 966, 7, "1w", "US influenza-like-illness weekly reports"),
    )
}


def dataset_names() -> list[str]:
    """Names of every supported forecasting dataset."""
    return list(DATASETS)


def get_spec(name: str) -> DatasetSpec:
    """Look up a dataset, with a helpful error for unknown names."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {list(DATASETS)}")
    return DATASETS[name]


def split_borders(name: str, L: int, max_rows: int | None = None) -> dict[str, tuple[int, int]]:
    """Row ranges [start, end) for each split.

    Args:
        name: A key of :data:`DATASETS`.
        L: Lookback length (val/test start ``L`` rows before their nominal border).
        max_rows: If given, use the first ``max_rows`` rows split 12:4:4 (smoke tests only).

    Returns:
        Mapping split -> (start, end).
    """
    spec = get_spec(name)
    if max_rows is not None:
        b1, b2, b3 = max_rows * 12 // 20, max_rows * 16 // 20, max_rows
    elif spec.month is not None:
        b1, b2, b3 = 12 * spec.month, 16 * spec.month, 20 * spec.month
    else:
        n = spec.n_rows
        n_train, n_test = int(n * 0.7), int(n * 0.2)
        b1, b2, b3 = n_train, n - n_test, n
    if b1 - L < 0:
        raise ValueError(f"lookback L={L} too long for train border {b1}")
    return {"train": (0, b1), "val": (b1 - L, b2), "test": (b2 - L, b3)}


def read_values(name: str, root: str | Path | None = None) -> np.ndarray:
    """Read the raw numeric channels of a dataset (``date`` column dropped), float64 (T, C)."""
    spec = get_spec(name)
    path = Path(root or DATA_ROOT) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python scripts/download_data.py --datasets {name}`")
    df = pd.read_csv(path)
    values = df.drop(columns=["date"], errors="ignore").to_numpy(dtype=np.float64)
    if values.shape[1] != spec.n_channels:
        raise ValueError(f"{path}: expected {spec.n_channels} channels, found {values.shape[1]}")
    return values


def load_scaled(
    name: str, L: int, root: str | Path | None = None, max_rows: int | None = None
) -> tuple[np.ndarray, dict[str, tuple[int, int]], StandardScaler]:
    """Load a dataset csv, fit a scaler on the train rows, and scale every row.

    Args:
        name: A key of :data:`DATASETS`.
        L: Lookback length (needed for the split borders).
        root: Directory containing ``{name}.csv``; defaults to ``data/raw``.
        max_rows: Optional row cap for smoke tests.

    Returns:
        (scaled data of shape (T, C) float32, split borders, fitted scaler).
    """
    values = read_values(name, root)
    borders = split_borders(name, L, max_rows)
    if len(values) < borders["test"][1]:
        raise ValueError(f"{name}: {len(values)} rows, but the split needs {borders['test'][1]}")
    values = values[: borders["test"][1]]
    scaler = StandardScaler()
    tr_start, tr_end = borders["train"]
    scaler.fit(values[tr_start:tr_end])
    return scaler.transform(values).astype(np.float32), borders, scaler


class ForecastDataset(Dataset):
    """Sliding-window dataset returning (x, y) = ((L, C), (H, C)) float32 tensors.

    Args:
        name: A key of :data:`DATASETS`.
        split: ``"train"``, ``"val"`` or ``"test"``.
        L: Lookback length.
        H: Forecast horizon.
        root: Directory with the raw csv files.
        max_rows: Optional row cap (smoke tests only, see module docstring).
    """

    def __init__(
        self,
        name: str,
        split: str,
        L: int,
        H: int,
        root: str | Path | None = None,
        max_rows: int | None = None,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.name, self.split, self.L, self.H = name, split, L, H
        scaled, self.borders, self.scaler = load_scaled(name, L, root, max_rows)
        start, end = self.borders[split]
        self.data = scaled[start:end]  # (split_rows, C), already scaled with train stats
        self.n_windows = len(self.data) - L - H + 1
        if self.n_windows <= 0:
            raise ValueError(f"{name}/{split}: {len(self.data)} rows too few for L={L}, H={H}")

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= idx < self.n_windows:
            raise IndexError(idx)
        x = self.data[idx : idx + self.L]
        y = self.data[idx + self.L : idx + self.L + self.H]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


ETTDataset = ForecastDataset  # backwards-compatible name


def get_loaders(
    name: str,
    L: int,
    H: int,
    batch_size: int,
    num_workers: int = 0,
    root: str | Path | None = None,
    max_rows: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test DataLoaders (only train is shuffled).

    Args:
        name: A key of :data:`DATASETS`.
        L: Lookback length.
        H: Forecast horizon.
        batch_size: Batch size for all loaders.
        num_workers: DataLoader workers.
        root: Directory with the raw csv files.
        max_rows: Optional row cap (smoke tests only).

    Returns:
        (train_loader, val_loader, test_loader).
    """
    loaders = []
    for split in SPLITS:
        ds = ForecastDataset(name, split, L, H, root=root, max_rows=max_rows)
        loaders.append(
            DataLoader(ds, batch_size=batch_size, shuffle=split == "train", num_workers=num_workers)
        )
    return loaders[0], loaders[1], loaders[2]

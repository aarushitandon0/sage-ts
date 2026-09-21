"""ETTh1 / ETTm1 multivariate forecasting datasets with the standard Informer split.

Borders (ETTh1; ETTm1 multiplies every border by 4):
    train [0, 12*30*24), val [12*30*24 - L, 16*30*24), test [16*30*24 - L, 20*30*24)
Val/test start L rows early so their first target window has a full lookback.
A StandardScaler is fit on the train rows only and applied to all splits.

``max_rows`` is for smoke tests only (configs/tiny.yaml): it keeps the first
``max_rows`` rows and places the borders in the same 12:4:4 ratio inside them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
SPLITS = ("train", "val", "test")
_BASE_BORDERS = {"ETTh1": 30 * 24, "ETTm1": 4 * 30 * 24}  # rows per "month"


def split_borders(name: str, L: int, max_rows: int | None = None) -> dict[str, tuple[int, int]]:
    """Row ranges [start, end) for each split.

    Args:
        name: ``"ETTh1"`` or ``"ETTm1"``.
        L: Lookback length (val/test start ``L`` rows before their nominal border).
        max_rows: If given, use the first ``max_rows`` rows split 12:4:4 (smoke tests only).

    Returns:
        Mapping split -> (start, end).
    """
    if name not in _BASE_BORDERS:
        raise ValueError(f"unknown ETT dataset {name!r}; expected one of {list(_BASE_BORDERS)}")
    if max_rows is None:
        month = _BASE_BORDERS[name]
        b1, b2, b3 = 12 * month, 16 * month, 20 * month
    else:
        b1, b2, b3 = max_rows * 12 // 20, max_rows * 16 // 20, max_rows
    if b1 - L < 0:
        raise ValueError(f"lookback L={L} too long for train border {b1}")
    return {"train": (0, b1), "val": (b1 - L, b2), "test": (b2 - L, b3)}


def load_scaled(
    name: str, L: int, root: str | Path | None = None, max_rows: int | None = None
) -> tuple[np.ndarray, dict[str, tuple[int, int]], StandardScaler]:
    """Load an ETT csv, fit a scaler on the train rows, and scale every row.

    Args:
        name: ``"ETTh1"`` or ``"ETTm1"``.
        L: Lookback length (needed for the split borders).
        root: Directory containing ``{name}.csv``; defaults to ``data/raw``.
        max_rows: Optional row cap for smoke tests.

    Returns:
        (scaled data of shape (T, 7) float32, split borders, fitted scaler).
    """
    path = Path(root or DATA_ROOT) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python scripts/download_data.py`")
    df = pd.read_csv(path)
    values = df.drop(columns=["date"]).to_numpy(dtype=np.float64)
    borders = split_borders(name, L, max_rows)
    values = values[: borders["test"][1]]
    scaler = StandardScaler()
    tr_start, tr_end = borders["train"]
    scaler.fit(values[tr_start:tr_end])
    return scaler.transform(values).astype(np.float32), borders, scaler


class ETTDataset(Dataset):
    """Sliding-window ETT dataset returning (x, y) = ((L, C), (H, C)) float32 tensors.

    Args:
        name: ``"ETTh1"`` or ``"ETTm1"``.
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
        name: ``"ETTh1"`` or ``"ETTm1"``.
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
        ds = ETTDataset(name, split, L, H, root=root, max_rows=max_rows)
        loaders.append(
            DataLoader(ds, batch_size=batch_size, shuffle=split == "train", num_workers=num_workers)
        )
    return loaders[0], loaders[1], loaders[2]

"""Convert the UCI Electricity Load Diagrams 2011-2014 file into a dashboard-ready CSV.

The UCI release is a semicolon-separated text file with decimal commas: one timestamp column
(15-minute steps) and 370 client columns (kW averaged over each 15 minutes; the UCI page says to
divide by 4 for kWh). Download it from
https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 (LD2011_2014.txt) and run:

    python scripts/prepare_uci_electricity.py --input data/raw/LD2011_2014.txt \
        --out data/raw/uci_electricity.csv --clients all --aggregate

The output has a ``date`` column and one column per selected client (or a single ``total``
column with ``--aggregate``). Readings are converted to kWh (kW / 4) and summed to hourly kWh by
default, which matches the
dashboard's hourly frequency and a 96-step lookback of four days.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def read_uci(path: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    """Read LD2011_2014.txt into a DataFrame indexed by timestamp.

    Args:
        path: The UCI text file.
        max_rows: Optional row cap for a quick preview.

    Returns:
        DataFrame with a DatetimeIndex and one column per client.

    Raises:
        ValueError: If the first column cannot be parsed as timestamps.
    """
    df = pd.read_csv(path, sep=";", decimal=",", index_col=0, nrows=max_rows)
    df.index = pd.to_datetime(df.index, errors="coerce")
    if df.index.isna().any():
        raise ValueError(f"{path}: the first column is not a timestamp column")
    return df.sort_index()


def select_clients(df: pd.DataFrame, clients: str | None, first: int | None) -> pd.DataFrame:
    """Select all, a comma-separated list, or the first ``first`` client columns."""
    if clients and clients.lower() != "all":
        names = [c.strip() for c in clients.split(",") if c.strip()]
        missing = [c for c in names if c not in df.columns]
        if missing:
            raise ValueError(f"unknown client column(s): {missing}")
        return df[names]
    if first is not None:
        return df.iloc[:, :first]
    return df


def to_kwh(df: pd.DataFrame) -> pd.DataFrame:
    """Convert 15-minute average-power readings (kW) to energy per reading (kWh = kW x 0.25 h)."""
    return df / 4.0


def to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Convert 15-minute kW readings to hourly energy totals (kWh per hour)."""
    return to_kwh(df).resample("h").sum()


def main() -> None:
    """Convert the UCI file and write a CSV with a ``date`` column."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="data/raw/LD2011_2014.txt")
    p.add_argument("--out", default="data/raw/uci_electricity.csv")
    p.add_argument("--clients", default="all", help="'all' or comma-separated column names, e.g. MT_001,MT_002")
    p.add_argument("--first", type=int, default=None, help="keep only the first N client columns")
    p.add_argument("--aggregate", action="store_true", help="sum the selected clients into one 'total' column")
    p.add_argument("--freq", choices=["15min", "hourly"], default="hourly")
    p.add_argument("--max-rows", type=int, default=None, help="read only the first N rows (preview)")
    args = p.parse_args()

    df = read_uci(args.input, args.max_rows)
    df = select_clients(df, args.clients, args.first)
    if args.aggregate:
        df = pd.DataFrame({"total": df.sum(axis=1)})
    df = to_hourly(df) if args.freq == "hourly" else to_kwh(df)
    out = df.reset_index().rename(columns={df.index.name or "index": "date"})
    out.columns = ["date", *list(df.columns)]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} rows x {out.shape[1] - 1} channel(s) to {args.out}")


if __name__ == "__main__":
    main()

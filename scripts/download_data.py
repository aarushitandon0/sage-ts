"""Download ETTh1.csv and ETTm1.csv from the public ETDataset repo into data/raw/.

Usage: python scripts/download_data.py [--out data/raw] [--force]
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv"
NAMES = ("ETTh1", "ETTm1")


def download(name: str, out_dir: Path, force: bool = False) -> Path:
    """Download one ETT csv file.

    Args:
        name: Dataset name, e.g. ``"ETTh1"``.
        out_dir: Destination directory.
        force: Re-download even if the file exists.

    Returns:
        Path of the downloaded file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{name}.csv"
    if dest.exists() and not force:
        print(f"{dest} already exists, skipping")
        return dest
    url = BASE_URL.format(name=name)
    print(f"downloading {url}")
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for name in NAMES:
        path = download(name, Path(args.out), args.force)
        with open(path) as f:
            n_rows = sum(1 for _ in f) - 1
        print(f"{name}: {n_rows} rows -> {path}")


if __name__ == "__main__":
    main()

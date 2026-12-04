"""Download benchmark data into data/raw/.

Forecasting (long-term forecasting benchmarks):
    ETTh1, ETTh2, ETTm1, ETTm2   from the official ETDataset repo (github.com/zhouhaoyi/ETDataset)
    weather, exchange_rate, electricity, traffic, national_illness
                                 from the Autoformer files mirrored in the Hugging Face dataset
                                 AutonLab/Timeseries-PILE (forecasting/autoformer/)
Anomaly detection (labelled, for experiments/anomaly_benchmark.py):
    nab                          the 7 realKnownCause series of the Numenta Anomaly Benchmark
                                 (github.com/numenta/NAB) and its combined_windows.json labels

Usage:
    python scripts/download_data.py                          # ETTh1 and ETTm1 (original default)
    python scripts/download_data.py --datasets ETTh2 weather exchange_rate nab
    python scripts/download_data.py --all                    # everything except electricity/traffic
    python scripts/download_data.py --all --include-large    # also electricity (~95 MB) and traffic (~130 MB)
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv"
HF_URL = "https://huggingface.co/datasets/AutonLab/Timeseries-PILE/resolve/main/forecasting/autoformer/{name}.csv"
NAB_URL = "https://raw.githubusercontent.com/numenta/NAB/master/{path}"

URLS: dict[str, str] = {
    **{n: ETT_URL.format(name=n) for n in ("ETTh1", "ETTh2", "ETTm1", "ETTm2")},
    **{n: HF_URL.format(name=n) for n in ("weather", "exchange_rate", "national_illness", "electricity", "traffic")},
}
LARGE = ("electricity", "traffic")
DEFAULT = ("ETTh1", "ETTm1")
NAB_FILES = (
    "ambient_temperature_system_failure",
    "cpu_utilization_asg_misconfiguration",
    "ec2_request_latency_system_failure",
    "machine_temperature_system_failure",
    "nyc_taxi",
    "rogue_agent_key_hold",
    "rogue_agent_key_updown",
)


def fetch(url: str, dest: Path, force: bool = False) -> Path:
    """Download ``url`` to ``dest`` atomically (via a .part file); skip if it exists unless ``force``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"{dest} already exists, skipping")
        return dest
    print(f"downloading {url}")
    tmp = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def download(name: str, out_dir: Path, force: bool = False) -> Path:
    """Download one forecasting csv.

    Args:
        name: Dataset name, e.g. ``"ETTh1"`` or ``"weather"``.
        out_dir: Destination directory.
        force: Re-download even if the file exists.

    Returns:
        Path of the downloaded file.
    """
    if name not in URLS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(URLS)} or 'nab'")
    return fetch(URLS[name], out_dir / f"{name}.csv", force)


def download_nab(out_dir: Path, force: bool = False) -> Path:
    """Download the NAB realKnownCause series and the label windows into ``out_dir/nab``."""
    nab = out_dir / "nab"
    fetch(NAB_URL.format(path="labels/combined_windows.json"), nab / "combined_windows.json", force)
    for f in NAB_FILES:
        fetch(NAB_URL.format(path=f"data/realKnownCause/{f}.csv"), nab / f"{f}.csv", force)
    return nab


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--datasets", nargs="+", default=None, help=f"any of {sorted(URLS)} or nab")
    parser.add_argument("--all", action="store_true", help="all datasets except electricity/traffic, plus nab")
    parser.add_argument("--include-large", action="store_true", help="with --all, also electricity and traffic")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.all:
        names = [n for n in URLS if n not in LARGE or args.include_large] + ["nab"]
    else:
        names = args.datasets or list(DEFAULT)
    out = Path(args.out)
    for name in names:
        if name == "nab":
            print(f"nab -> {download_nab(out, args.force)}")
            continue
        path = download(name, out, args.force)
        with open(path) as f:
            n_rows = sum(1 for _ in f) - 1
        print(f"{name}: {n_rows} rows -> {path}")


if __name__ == "__main__":
    main()

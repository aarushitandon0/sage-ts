"""Print the number of train/val/test windows for the datasets present in data/raw.

Usage: python scripts/count_windows.py [--L 96] [--H 96] [--datasets ETTh1 weather]
"""

from __future__ import annotations

import argparse

from sage.data.ett import DATA_ROOT, ETTDataset, dataset_names


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=int, default=96)
    parser.add_argument("--H", type=int, default=96)
    parser.add_argument("--datasets", nargs="+", default=None, help="default: every downloaded dataset")
    args = parser.parse_args()
    print(f"L={args.L} H={args.H}")
    names = args.datasets or [n for n in dataset_names() if (DATA_ROOT / f"{n}.csv").exists()]
    for name in names:
        counts = {s: len(ETTDataset(name, s, args.L, args.H)) for s in ("train", "val", "test")}
        print(f"{name}: " + "  ".join(f"{s}={n}" for s, n in counts.items()))


if __name__ == "__main__":
    main()

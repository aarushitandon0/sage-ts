"""Print the number of train/val/test windows for ETTh1 and ETTm1.

Usage: python scripts/count_windows.py [--L 96] [--H 96]
"""

from __future__ import annotations

import argparse

from sage.data.ett import ETTDataset


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=int, default=96)
    parser.add_argument("--H", type=int, default=96)
    args = parser.parse_args()
    print(f"L={args.L} H={args.H}")
    for name in ("ETTh1", "ETTm1"):
        counts = {s: len(ETTDataset(name, s, args.L, args.H)) for s in ("train", "val", "test")}
        print(f"{name}: " + "  ".join(f"{s}={n}" for s, n in counts.items()))


if __name__ == "__main__":
    main()

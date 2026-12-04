"""Merge several finished grid result directories into one, so tables and analysis see every run.

Each input directory holds ``results.csv`` and ``ckpt/<run_id>/`` (as written by run_grid.py and
downloaded from Colab). The merged directory gets the concatenated ``results.csv`` and a copy of every
run's checkpoint directory. Nothing is retrained and no metric is changed.

Safety checks (the merge refuses rather than guessing):
    * no run_id may appear twice;
    * every run must have ``ckpt/<run_id>/best.pt``;
    * runs of the same (dataset, model, router, tags, L, H) must have the same parameter count, i.e.
      the grids used the same model size;
    * the output directory must be new or empty.

Usage:
    python scripts/merge_grids.py --out results/colab/cpu_full_all \
        results/colab/cpu_full results/colab/cpu_full_seeds12 results/colab/router_fix
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

KEY = ["dataset", "model", "router", "L", "H"]


def merge_grids(inputs: list[str | Path], out: str | Path) -> pd.DataFrame:
    """Concatenate results and copy checkpoints of several grid directories into ``out``.

    Args:
        inputs: Grid result directories, each with ``results.csv`` and ``ckpt/``.
        out: Destination directory (created; must not contain files already).

    Returns:
        The merged results table (also written to ``out/results.csv``).

    Raises:
        ValueError: duplicate run ids, or parameter counts that differ within a model group.
        FileNotFoundError: a missing results.csv or best.pt.
        FileExistsError: ``out`` exists and is not empty.
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; remove it or choose another --out")
    frames = []
    for d in map(Path, inputs):
        df = pd.read_csv(d / "results.csv")
        df["src_dir"] = str(d)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    dup = df["run_id"][df["run_id"].duplicated()].tolist()
    if dup:
        raise ValueError(f"duplicate run_id(s) across inputs: {dup}")
    for row in df.itertuples():
        if not (Path(row.src_dir) / "ckpt" / row.run_id / "best.pt").is_file():
            raise FileNotFoundError(f"missing checkpoint for {row.run_id} in {row.src_dir}")
    if "params" in df.columns:
        cols = KEY + (["tags"] if "tags" in df.columns else [])  # tagged variants (e.g. pm) differ in size by design
        key = df[cols].fillna("").astype(str).agg("|".join, axis=1)
        n_params = df.groupby(key)["params"].nunique()
        bad = n_params[n_params > 1].index.tolist()
        if bad:
            raise ValueError(f"params differ within model group(s) {bad}: the grids used different model sizes")
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    for row in df.itertuples():
        shutil.copytree(Path(row.src_dir) / "ckpt" / row.run_id, out / "ckpt" / row.run_id)
    df = df.drop(columns="src_dir")
    df.to_csv(out / "results.csv", index=False)
    return df


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="grid result directories to merge")
    p.add_argument("--out", required=True, help="new directory for the merged grid")
    a = p.parse_args()
    df = merge_grids(a.inputs, a.out)
    print(f"merged {len(df)} runs from {len(a.inputs)} grids into {a.out}")


if __name__ == "__main__":
    main()

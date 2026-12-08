"""Export what the offline demo needs into app/assets: slim checkpoints, scaler, thresholds, sample CSV.

Usage:
    python scripts/export_demo_assets.py --sage-ckpt results/ckpt/ETTh1_sage_learned_L96_H96_s0 \\
        [--mamba-ckpt results/ckpt/ETTh1_mamba_only_L96_H96_s0] \\
        [--transformer-ckpt results/ckpt/ETTh1_transformer_only_L96_H96_s0] [--rows 480]

Writes app/assets/{sage_ts,mamba_only,transformer_only}/{best.pt,meta.json}, scaler.json (the
train-split StandardScaler the checkpoint was trained with), thresholds.json (per-channel 99th
percentile of train-split burstiness) and sample_window.csv (raw ETTh1 test-split rows).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from sage.data.ett import DATA_ROOT, load_scaled
from sage.utils.analysis import train_threshold
from sage.utils.checkpoint import read_meta


def export_model(src: str, dest: Path, expect: dict | None = None) -> dict:
    """Copy a checkpoint's weights (no optimiser state) and metadata to ``dest``; returns the metadata."""
    meta, ckpt = read_meta(src)
    if meta["dataset"] != "ETTh1" or (meta["L"], meta["H"]) != (96, 96):
        raise SystemExit(f"{src}: the demo needs an ETTh1 L=96 H=96 run, got {meta['dataset']} L={meta['L']} H={meta['H']}")
    if expect and (meta["max_rows"], meta["model_cfg"]) != (expect["max_rows"], expect["model_cfg"]):
        raise SystemExit(f"{src}: trained with a different data slice/model config than the sage checkpoint")
    dest.mkdir(parents=True, exist_ok=True)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
    torch.save({"model": state}, dest / "best.pt")
    (dest / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    """Write all demo assets."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sage-ckpt", required=True)
    p.add_argument("--mamba-ckpt", default=None)
    p.add_argument("--transformer-ckpt", default=None)
    p.add_argument("--out", default="app/assets")
    p.add_argument("--rows", type=int, default=480, help="rows of the test split to export as the sample window")
    args = p.parse_args()
    out = Path(args.out)
    meta = export_model(args.sage_ckpt, out / "sage_ts")
    for name, src in (("mamba_only", args.mamba_ckpt), ("transformer_only", args.transformer_ckpt)):
        if src:
            export_model(src, out / name, expect=meta)

    L, max_rows = meta["L"], meta.get("max_rows")
    data, borders, scaler = load_scaled("ETTh1", L, max_rows=max_rows)
    df = pd.read_csv(DATA_ROOT / "ETTh1.csv")
    columns = [c for c in df.columns if c != "date"]
    (out / "scaler.json").write_text(json.dumps(
        {"columns": columns, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}, indent=2))
    thr = {c: train_threshold("ETTh1", i, L, 99.0, max_rows) for i, c in enumerate(columns)}
    (out / "thresholds.json").write_text(json.dumps(thr, indent=2))
    t0, t1 = borders["test"]
    df.iloc[t0 : min(t1, t0 + args.rows)].to_csv(out / "sample_window.csv", index=False)
    print(f"wrote demo assets to {out}: {sorted(p.name for p in out.iterdir())}")


if __name__ == "__main__":
    main()

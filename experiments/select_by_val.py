"""Validation-only selection of the training protocol (stage A) and the final SAGE-TS variant (stage B).

Test metrics are never read for a choice: only ``best_val_mse`` (the early-stopping validation MSE)
enters the scores. Test numbers appear only in the summary, after the choice is made.

protocol  For each protocol config ``<stem>.yaml`` the grid results are read from
          ``<results-root>/<stem>/results.csv``. Per (dataset, label, L, H) the mean validation MSE over
          seeds is divided by the best of all protocols, and these ratios are averaged over every model
          and dataset, so every model counts equally (the choice does not favour SAGE-TS). The protocol
          with the lowest score wins; its lr, weight decay, max_epochs, patience and dropout are written to
          ``selected_protocol.json`` for ``run_grid.py --protocol``.
variant   Among the SAGE-TS labels (routing controls ``random`` excluded), the score is the mean over the
          DEV datasets of the seed-mean validation MSE relative to the best candidate on that dataset. The
          held-out dataset is never read for this. ``--summary`` then writes ``final_summary.md``: test MSE
          (mean ± std over seeds) of the selected variant against every other model on every dataset,
          held-out included, with seed-paired differences.

Usage:
    python experiments/select_by_val.py protocol --configs configs/protocol_*.yaml --results-root <dir> \\
        --out <dir>/selected_protocol.json
    python experiments/select_by_val.py variant --csv <dir>/results.csv --dev ETTh1,ETTh2,exchange_rate \\
        --out <dir>/selected_variant.json --summary <dir>/final_summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sage.utils.config import load_config
from sage.utils.labels import display_name, frame_labels, order_labels

GROUP = ["dataset", "label", "L", "H"]
PROTOCOL_KEYS = {"train": ["lr", "weight_decay", "max_epochs", "patience"], "model": ["dropout"]}
CONTROL_ROUTERS = ("random",)


def _read(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["label"] = frame_labels(df)
    return df


def select_protocol(configs: list[str | Path], results_root: str | Path, out: str | Path) -> dict:
    """Pick the protocol with the lowest mean relative validation MSE over all models and datasets.

    Args:
        configs: Protocol config files; results of ``<stem>`` are in ``<results_root>/<stem>/results.csv``.
        results_root: Parent directory of the per-protocol result folders.
        out: JSON file to write (``name``, ``config``, ``overrides``, ``scores``, ``criterion``).

    Returns:
        The written dict.

    Raises:
        ValueError: a protocol lacks a (dataset, model) cell another one has (incomplete sweep).
    """
    vals = {}
    for c in map(Path, configs):
        df = _read(Path(results_root) / c.stem / "results.csv")
        vals[c.stem] = df.groupby(GROUP)["best_val_mse"].mean()
    table = pd.DataFrame(vals)
    missing = table[table.isna().any(axis=1)]
    if len(missing):
        raise ValueError(f"incomplete sweep, missing cells:\n{missing}")
    rel = table.div(table.min(axis=1), axis=0)
    scores = rel.mean(axis=0).sort_values()
    best = str(scores.index[0])
    cfg = load_config(next(c for c in map(Path, configs) if c.stem == best))
    result = {
        "name": best, "config": str(next(c for c in configs if Path(c).stem == best)),
        "overrides": {sec: {k: cfg[sec][k] for k in keys} for sec, keys in PROTOCOL_KEYS.items()},
        "scores": {k: float(v) for k, v in scores.items()},
        "criterion": "mean over (dataset, model) of best_val_mse / min over protocols (validation only)",
        "per_model": {str(k): {p: float(rel.loc[k, p]) for p in rel.columns} for k in rel.index},
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2))
    return result


def _is_candidate(label: str, df: pd.DataFrame) -> bool:
    row = df[df["label"] == label].iloc[0]
    return row["model"] == "sage_ts" and row["router"] not in CONTROL_ROUTERS


def select_variant(csv_path: str | Path, dev: list[str], out: str | Path) -> dict:
    """Pick the SAGE-TS variant with the best relative validation MSE over the dev datasets.

    Args:
        csv_path: Final grid results.
        dev: Dev datasets (the held-out dataset must not be listed).
        out: JSON file to write (``label``, ``scores``, ``dev``, ``criterion``).

    Returns:
        The written dict.
    """
    df = _read(csv_path)
    df = df[df["dataset"].isin(dev)]
    cands = [l for l in order_labels(df["label"]) if _is_candidate(l, df)]
    val = df[df["label"].isin(cands)].groupby(["dataset", "label"])["best_val_mse"].mean().unstack("label")
    if val.isna().any().any() or set(val.index) != set(dev):
        raise ValueError(f"every candidate needs results on every dev dataset:\n{val}")
    rel = val.div(val.min(axis=1), axis=0)
    scores = rel.mean(axis=0).sort_values()
    result = {"label": str(scores.index[0]), "scores": {k: float(v) for k, v in scores.items()}, "dev": list(dev),
              "criterion": "mean over dev datasets of seed-mean best_val_mse / best candidate (validation only)"}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2))
    return result


def summary_markdown(csv_path: str | Path, selected: str, dev: list[str]) -> str:
    """Test MSE of the selected SAGE-TS variant against every other model, with seed-paired differences.

    Δ = selected minus the other model, paired by seed (negative = the selected SAGE-TS is better);
    "beats" means Δ < 0 on every seed and |mean Δ| larger than its standard deviation.
    """
    df = _read(csv_path)
    lines = [f"# Final summary: selected SAGE-TS = {display_name(selected)} (`{selected}`)", "",
             "Chosen on validation MSE of the dev datasets only. Test MSE on the normalised scale, mean ± std over "
             "seeds. Δ = selected − model, paired by seed (negative = SAGE-TS better).", ""]
    for ds in sorted(df["dataset"].unique(), key=lambda d: (d not in dev, d)):
        sub = df[df["dataset"] == ds]
        mine = sub[sub["label"] == selected].set_index("seed")["mse"]
        tag = "dev" if ds in dev else "held-out"
        lines += [f"## {ds} ({tag})", "", "| Model | test MSE | Δ vs selected (paired) | verdict |", "|---|---|---|---|"]
        for label in order_labels(sub["label"]):
            m = sub[sub["label"] == label].set_index("seed")["mse"]
            cell = f"{m.mean():.3f} ± {m.std(ddof=1):.3f}" if len(m) > 1 else f"{m.mean():.3f}"
            if label == selected:
                lines.append(f"| **{display_name(label)}** | **{cell}** | – | selected |")
                continue
            d = (mine - m).dropna()
            if len(d) == 0:
                lines.append(f"| {display_name(label)} | {cell} | – | – |")
                continue
            sd = d.std(ddof=1) if len(d) > 1 else np.nan
            if (d < 0).all() and (np.isnan(sd) or abs(d.mean()) > sd):
                verdict = "SAGE-TS better"
            elif (d > 0).all() and (np.isnan(sd) or abs(d.mean()) > sd):
                verdict = "SAGE-TS worse"
            else:
                verdict = "within noise"
            lines.append(f"| {display_name(label)} | {cell} | {d.mean():+.3f} ± {0 if np.isnan(sd) else sd:.3f} | {verdict} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("protocol")
    a.add_argument("--configs", nargs="+", required=True)
    a.add_argument("--results-root", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("variant")
    b.add_argument("--csv", required=True)
    b.add_argument("--dev", required=True, help="comma-separated dev datasets (never the held-out one)")
    b.add_argument("--out", required=True)
    b.add_argument("--summary", default=None, help="also write the final summary markdown here")
    args = p.parse_args()
    if args.mode == "protocol":
        r = select_protocol(args.configs, args.results_root, args.out)
        print(f"selected protocol: {r['name']} {r['overrides']}")
        for k, v in r["scores"].items():
            print(f"  {k:28s} mean relative val MSE {v:.4f}")
        return
    dev = [d.strip() for d in args.dev.split(",") if d.strip()]
    r = select_variant(args.csv, dev, args.out)
    print(f"selected SAGE-TS variant: {r['label']}")
    for k, v in r["scores"].items():
        print(f"  {k:34s} mean relative val MSE {v:.4f}")
    if args.summary:
        md = summary_markdown(args.csv, r["label"], dev)
        Path(args.summary).write_text(md, encoding="utf-8")
        print(f"wrote summary to {args.summary}")


if __name__ == "__main__":
    main()

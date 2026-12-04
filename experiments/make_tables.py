"""Render results.csv as ``tables.md`` and ``tables.tex`` (mean ± sample std over seeds, best per column in bold).

Table 1: main grid (L=96), one column pair (MSE, MAE) per dataset and horizon.
Table 2: long-lookback data points (L != 96), single seed so no std.
Metrics are on the normalised scale. The LaTeX file needs ``\\usepackage{booktabs}``.

Usage:
    python experiments/make_tables.py [--csv results/results.csv] [--out-dir results]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MAIN_L = 96
ORDER = ["dlinear", "mamba_only", "transformer_only", "sage_learned", "sage_wavelet_only", "sage_length_based", "sage_random", "sage_wavelet_calibrated", "sage_wavelet_prior"]
NAMES = {
    "dlinear": "DLinear", "mamba_only": "Mamba-only", "transformer_only": "Transformer-only", "sage_learned": "SAGE-TS (learned)",
    "sage_wavelet_only": "SAGE-TS (wavelet-only)", "sage_length_based": "SAGE-TS (length-based)",
    "sage_random": "SAGE-TS (random)", "sage_wavelet_calibrated": "SAGE-TS (wavelet, calibrated)",
    "sage_wavelet_prior": "SAGE-TS (wavelet prior + learned)",
}


def load_results(csv_path: str | Path) -> pd.DataFrame:
    """Read results.csv and add a ``label`` column (``mamba_only``, ``sage_learned``, ...)."""
    df = pd.read_csv(csv_path)
    df["router"] = df["router"].fillna("")
    df["label"] = np.where(df["model"] == "sage_ts", "sage_" + df["router"], df["model"])
    return df


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, sample std (ddof=1; NaN for one seed) and seed count of MSE/MAE per (dataset, L, H, label)."""
    g = df.groupby(["dataset", "L", "H", "label"])
    out = g.agg(mse_mean=("mse", "mean"), mse_std=("mse", "std"), mae_mean=("mae", "mean"),
                mae_std=("mae", "std"), n=("seed", "nunique")).reset_index()
    return out


def fmt(mean: float, std: float, bold: bool, tex: bool, digits: int = 3) -> str:
    """``mean ± std`` (just ``mean`` when std is undefined), bold in markdown or LaTeX."""
    s = f"{mean:.{digits}f}" if np.isnan(std) else (
        f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}" if tex else f"{mean:.{digits}f} ± {std:.{digits}f}")
    if not bold:
        return s
    return f"\\textbf{{{s}}}" if tex else f"**{s}**"


def build_table(agg: pd.DataFrame, L_sel) -> tuple[list[str], list[list[str]], list[list[str]], list[tuple[str, int, int]]]:
    """Cells for one table, in markdown and LaTeX flavours.

    Args:
        agg: Output of :func:`aggregate`.
        L_sel: Callable ``L -> bool`` selecting lookbacks.

    Returns:
        (header labels, markdown rows, tex rows, column groups (dataset, L, H)); empty rows if no data.
    """
    sub = agg[agg["L"].map(L_sel)]
    groups = sorted({(d, L, H) for d, L, H in zip(sub["dataset"], sub["L"], sub["H"])},
                    key=lambda t: (t[0], t[1], t[2]))
    labels = [l for l in ORDER if l in set(sub["label"])] + sorted(set(sub["label"]) - set(ORDER))
    if not groups:
        return [], [], [], []
    lookup = {(r.dataset, r.L, r.H, r.label): r for r in sub.itertuples()}
    cols = [(g, m) for g in groups for m in ("mse", "mae")]
    best = {}
    for g, m in cols:  # lowest mean at display precision (ties share bold)
        vals = {l: round(getattr(lookup[(*g, l)], f"{m}_mean"), 3) for l in labels if (*g, l) in lookup}
        best[(g, m)] = min(vals.values()) if vals else None
    md, tx = [], []
    for l in labels:
        rm, rt = [NAMES.get(l, l)], [NAMES.get(l, l)]
        for g, m in cols:
            r = lookup.get((*g, l))
            if r is None:
                rm.append("–"), rt.append("--")
                continue
            mean, std = getattr(r, f"{m}_mean"), getattr(r, f"{m}_std")
            is_best = round(mean, 3) == best[(g, m)]
            rm.append(fmt(mean, std, is_best, False)), rt.append(fmt(mean, std, is_best, True))
        md.append(rm), tx.append(rt)
    header = [f"{d} L={L} H={H} {m.upper()}" for (d, L, H), m in cols]
    return header, md, tx, groups


def to_markdown(title: str, header: list[str], rows: list[list[str]], note: str) -> str:
    """One markdown table with a title and footnote."""
    lines = [f"### {title}", "", "| Model | " + " | ".join(header) + " |", "|---|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + f"\n\n{note}\n"


def to_latex(title: str, groups: list[tuple[str, int, int]], rows: list[list[str]], note: str) -> str:
    """One booktabs LaTeX table with a two-level header (dataset/lookback/horizon over MSE, MAE)."""
    n = len(groups)
    top = " & ".join(f"\\multicolumn{{2}}{{c}}{{{d} ($L$={L}, $H$={H})}}" for d, L, H in groups)
    cmid = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(n))
    sub = " & ".join(["MSE & MAE"] * n)
    body = "\n".join(" & ".join(r) + " \\\\" for r in rows)
    return (f"% {title}\n\\begin{{table}}[t]\n\\centering\n\\small\n\\begin{{tabular}}{{l{'cc' * n}}}\n\\toprule\n"
            f"Model & {top} \\\\\n{cmid}\n & {sub} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
            f"\\caption{{{title}. {note}}}\n\\end{{table}}\n")


def main() -> None:
    """Write ``tables.md`` and ``tables.tex`` next to the results file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="results/results.csv")
    p.add_argument("--out-dir", default=None, help="default: directory of --csv")
    args = p.parse_args()
    out_dir = Path(args.out_dir or Path(args.csv).parent)
    df = load_results(args.csv)
    agg = aggregate(df)
    specs = [
        (f"Test error, lookback {MAIN_L} (normalised scale)", lambda L: L == MAIN_L,
         "Mean ± sample std over seeds (n = {n}); bold = best mean per column."),
        ("Long-lookback data point (normalised scale)", lambda L: L != MAIN_L,
         "Single seed, so no std; bold = best per column."),
    ]
    md, tex = ["# Results\n"], ["% requires \\usepackage{booktabs}\n"]
    for title, sel, note in specs:
        header, rows_md, rows_tx, groups = build_table(agg, sel)
        if not rows_md:
            continue
        n_seeds = sorted(set(agg[agg["L"].map(sel)]["n"]))
        note = note.format(n="/".join(map(str, n_seeds)))
        md.append(to_markdown(title, header, rows_md, note))
        tex.append(to_latex(title, groups, rows_tx, note.replace("±", "$\\pm$")))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "tables.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"wrote {out_dir / 'tables.md'} and {out_dir / 'tables.tex'} from {len(df)} runs")


if __name__ == "__main__":
    main()

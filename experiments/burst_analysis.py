"""Burst-stratified evaluation and router diagnostics for a finished grid (inference only, CPU is fine).

The core hypothesis of SAGE-TS is that content routing helps on *bursty* inputs. Average test MSE mixes
a few bursty windows with many calm ones, so this script splits the test windows by the burstiness of
their **input** (lookback only, no leakage):

    window burstiness  = max over channels and steps of the per-step Haar score of the RevIN-standardised
                         lookback (the same score the router sees)
    bursty window      = burstiness above the ``--quantile`` percentile of the TRAIN windows' burstiness

and reports MSE/MAE on all, bursty and calm test windows for every run. For SAGE-TS runs it also
reports how the gate behaves on the test split:

    transformer_share  fraction of patches with g > 0.5 (per layer)
    gate_burst_corr    Pearson correlation between log(1 + b) and g over all test patches (per layer);
                       > 0 means bursty patches are sent towards the Transformer, as designed

Outputs in --out (default <results-dir>/analysis): burst_eval.csv, router_diag.csv, burst_analysis.md,
burst_mse.png.

Usage:
    python experiments/burst_analysis.py --results-dir results/colab/cpu_full
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sage.data.ett import ForecastDataset
from sage.models.wavelet import burstiness_per_step
from sage.utils.checkpoint import load_run_model
from sage.utils.plotting import INK_2, MODEL_COLORS, apply_style, plt, save
from sage.utils.seed import resolve_device

LABEL_ORDER = ["dlinear", "mamba_only", "transformer_only", "sage_learned", "sage_wavelet_only",
               "sage_length_based", "sage_random", "sage_wavelet_calibrated",
               "sage_wavelet_prior"]
SHORT = {"dlinear": "DLinear", "mamba_only": "Mamba", "transformer_only": "Transformer",
         "sage_learned": "SAGE learned", "sage_wavelet_only": "SAGE wavelet", "sage_length_based": "SAGE length",
         "sage_random": "SAGE random", "sage_wavelet_calibrated": "SAGE calibrated",
         "sage_wavelet_prior": "SAGE prior"}


def window_burstiness(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Per-window input burstiness.

    Args:
        x: (B, L, C) lookback windows on the dataset's normalised scale.
        eps: RevIN variance floor.

    Returns:
        (B,) max over channels and steps of the per-step score of the RevIN-standardised lookback.
    """
    B, L, C = x.shape
    z = x.transpose(1, 2).reshape(B * C, L)
    z = (z - z.mean(1, keepdim=True)) / torch.sqrt(z.var(1, unbiased=False, keepdim=True) + eps)
    return burstiness_per_step(z).reshape(B, C * L).amax(1)


def split_burstiness(ds: ForecastDataset, batch: int = 1024) -> np.ndarray:
    """Input burstiness of every window of a dataset split, shape (len(ds),)."""
    out = []
    for i in range(0, len(ds), batch):
        x = torch.stack([ds[j][0] for j in range(i, min(i + batch, len(ds)))])
        out.append(window_burstiness(x).numpy())
    return np.concatenate(out)


@torch.no_grad()
def predict(model: torch.nn.Module, ds: ForecastDataset, device: torch.device, batch: int = 256,
            want_aux: bool = False) -> tuple[np.ndarray, np.ndarray, dict | None]:
    """Run a model over a split.

    Returns:
        (per-window MSE (n,), per-window MAE (n,), aux dict with ``burstiness`` (n*C, N) and
        ``gates`` (n_layers, n*C, N) for SAGE-TS when ``want_aux``, else None).
    """
    mse, mae, bs, gs = [], [], [], []
    for i in range(0, len(ds), batch):
        items = [ds[j] for j in range(i, min(i + batch, len(ds)))]
        x = torch.stack([a for a, _ in items]).to(device)
        y = torch.stack([b for _, b in items]).to(device)
        if want_aux:
            pred, aux = model(x, return_aux=True)
            bs.append(aux["burstiness"].reshape(aux["burstiness"].shape[0], -1).cpu())
            gs.append(torch.stack([g.reshape(g.shape[0], -1) for g in aux["gates"]]).cpu())
        else:
            pred = model(x)
        err = pred - y
        mse.append(err.pow(2).mean((1, 2)).cpu().numpy())
        mae.append(err.abs().mean((1, 2)).cpu().numpy())
    aux_out = {"burstiness": torch.cat(bs).numpy(), "gates": torch.cat(gs, 1).numpy()} if want_aux else None
    return np.concatenate(mse), np.concatenate(mae), aux_out


def gate_diagnostics(aux: dict) -> list[dict]:
    """Per-layer transformer share and gate/burstiness correlation."""
    lb = np.log1p(aux["burstiness"]).ravel()
    rows = []
    for k, g in enumerate(aux["gates"]):
        g = g.ravel()
        corr = float(np.corrcoef(lb, g)[0, 1]) if g.std() > 1e-8 else float("nan")
        rows.append({"layer": k + 1, "transformer_share": float((g > 0.5).mean()), "gate_mean": float(g.mean()),
                     "gate_burst_corr": corr})
    return rows


def label_of(meta: dict) -> str:
    """Table label (``mamba_only``, ``sage_learned``, ...)."""
    return f"sage_{meta['router']}" if meta["model"] == "sage_ts" else meta["model"]


def analyse(results_dir: Path, quantile: float, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every run under ``results_dir/ckpt``; returns (burst_eval, router_diag) tables."""
    evals, diags, cache = [], [], {}
    for run in sorted((results_dir / "ckpt").glob("*/best.pt")):
        model, meta = load_run_model(run, device)
        key = (meta["dataset"], meta["L"], meta["H"])
        if key not in cache:
            tr = ForecastDataset(meta["dataset"], "train", meta["L"], meta["H"], max_rows=meta.get("max_rows"))
            te = ForecastDataset(meta["dataset"], "test", meta["L"], meta["H"], max_rows=meta.get("max_rows"))
            thr = float(np.percentile(split_burstiness(tr), quantile))  # train split only
            cache[key] = (te, split_burstiness(te) > thr, thr)
        te, bursty, thr = cache[key]
        is_sage = meta["model"] == "sage_ts"
        mse, mae, aux = predict(model, te, device, want_aux=is_sage)
        label = label_of(meta)
        evals.append({
            "dataset": meta["dataset"], "H": meta["H"], "label": label, "seed": meta["seed"],
            "mse_all": mse.mean(), "mae_all": mae.mean(), "mse_bursty": mse[bursty].mean(),
            "mae_bursty": mae[bursty].mean(), "mse_calm": mse[~bursty].mean(), "mae_calm": mae[~bursty].mean(),
            "n_bursty": int(bursty.sum()), "n_test": len(bursty), "threshold": thr,
        })
        if is_sage:
            for r in gate_diagnostics(aux):
                diags.append({"dataset": meta["dataset"], "H": meta["H"], "label": label, "seed": meta["seed"], **r})
        print(f"  {run.parent.name}: all {mse.mean():.4f} bursty {mse[bursty].mean():.4f} calm {mse[~bursty].mean():.4f}")
    return pd.DataFrame(evals), pd.DataFrame(diags)


def _order(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_o"] = df["label"].map({l: i for i, l in enumerate(LABEL_ORDER)}).fillna(99)
    return df.sort_values(["dataset", "H", "_o"]).drop(columns="_o")


def to_markdown(ev: pd.DataFrame, dg: pd.DataFrame, quantile: float) -> str:
    """Burst-stratified table (best per dataset bold) and router diagnostics table."""
    ev = _order(ev.groupby(["dataset", "H", "label"], as_index=False).mean(numeric_only=True))
    lines = ["# Burst-stratified test error and router diagnostics", "",
             f"Bursty window = input burstiness above the train {quantile:g}th percentile (lookback only). "
             "MSE on the normalised scale; bold = best per dataset and column; mean over seeds.", ""]
    for (d, H), g in ev.groupby(["dataset", "H"], sort=False):
        nb, nt = int(g["n_bursty"].iloc[0]), int(g["n_test"].iloc[0])
        lines += [f"## {d}, H = {H} ({nb} of {nt} test windows bursty)", "",
                  "| Model | MSE all | MSE bursty | MSE calm | bursty / calm |", "|---|---|---|---|---|"]
        best = {c: g[c].min() for c in ("mse_all", "mse_bursty", "mse_calm")}
        for r in g.itertuples():
            cells = [f"**{getattr(r, c):.4f}**" if np.isclose(getattr(r, c), best[c]) else f"{getattr(r, c):.4f}"
                     for c in ("mse_all", "mse_bursty", "mse_calm")]
            lines.append(f"| {r.label} | " + " | ".join(cells) + f" | {r.mse_bursty / r.mse_calm:.2f} |")
        lines.append("")
    if len(dg):
        dg = _order(dg.groupby(["dataset", "H", "label", "layer"], as_index=False).mean(numeric_only=True))
        lines += ["## Router diagnostics (test split)", "",
                  "transformer share = fraction of patches with g > 0.5; corr = Pearson(log(1 + b), g) over patches "
                  "(positive = bursty patches go to the Transformer, as designed).", "",
                  "| Dataset | Router | Layer | Transformer share | Mean gate | corr(burstiness, gate) |",
                  "|---|---|---|---|---|---|"]
        for r in dg.itertuples():
            lines.append(f"| {r.dataset} | {r.label} | {r.layer} | {r.transformer_share:.3f} | {r.gate_mean:.3f} | "
                         f"{r.gate_burst_corr:+.3f} |")
    return "\n".join(lines) + "\n"


def plot(ev: pd.DataFrame, out: Path) -> Path:
    """Bursty-window MSE relative to calm-window MSE per model, one panel per dataset."""
    apply_style()
    ev = _order(ev.groupby(["dataset", "H", "label"], as_index=False).mean(numeric_only=True))
    groups = list(ev.groupby(["dataset", "H"], sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4.2), squeeze=False, layout="constrained")
    for ax, ((d, H), g) in zip(axes[0], groups):
        x = np.arange(len(g))
        ax.bar(x - 0.2, g["mse_calm"], 0.38, color=[MODEL_COLORS.get(l, INK_2) for l in g["label"]], alpha=0.45,
               label="calm windows")
        ax.bar(x + 0.2, g["mse_bursty"], 0.38, color=[MODEL_COLORS.get(l, INK_2) for l in g["label"]],
               label="bursty windows", edgecolor=INK_2, lw=0.6)
        ax.set_xticks(x, [SHORT.get(l, l) for l in g["label"]], fontsize=7, rotation=45, ha="right")
        ax.set_title(f"{d}, H = {H}")
    axes[0][0].set_ylabel("test MSE (normalised); light = calm, dark = bursty")
    fig.suptitle("Error on calm vs bursty test windows (split by input burstiness)")
    return save(fig, out)


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", required=True, help="grid results dir containing ckpt/<run_id>/best.pt")
    p.add_argument("--quantile", type=float, default=90.0, help="train percentile that defines a bursty window")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    results_dir = Path(args.results_dir)
    out = Path(args.out or results_dir / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    ev, dg = analyse(results_dir, args.quantile, resolve_device(args.device))
    ev.to_csv(out / "burst_eval.csv", index=False)
    dg.to_csv(out / "router_diag.csv", index=False)
    md = to_markdown(ev, dg, args.quantile)
    (out / "burst_analysis.md").write_text(md, encoding="utf-8")
    plot(ev, out / "burst_mse.png")
    print(md)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

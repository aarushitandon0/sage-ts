"""Synthetic spike experiment: can the models forecast forecastable spikes?

Trains mamba_only, transformer_only and SAGE-TS (length_based, wavelet_only, learned) on Task A
(periodic spikes) and Task B (spike echo), L=512, H=96, seeds 0,1,2, with the SAME optimiser,
epochs, data and selection rule (best val MSE) for every model, then evaluates on test series.

Reported per model (mean +/- std over seeds): overall MSE/MAE, spike-window MSE (masked steps),
calm MSE (steps away from every spike), and for Task B the MSE over echo-only windows (horizon
has an echo but no primary). A non-model reference row, ``ref_spike_blind``, forecasts the true
calm signal perfectly but never predicts a spike: its spike-window MSE is the "missed the spike"
error level.

Outputs: results/synthetic_results.csv (aggregated), results/synthetic_runs.csv (per run),
results/figs/synthetic_spike_mse.png, results/figs/synthetic_forecast_examples.png.

Usage:
    python experiments/synthetic_experiment.py --workers 5 --threads 2
    python experiments/synthetic_experiment.py --quick          # pipeline smoke test
    python experiments/synthetic_experiment.py --plot-only      # redo tables/figures from saved runs
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from sage.data.synthetic import SyntheticDataset, echo_only_windows
from sage.models.factory import build_model
from sage.models.layers import count_parameters
from sage.utils.config import load_config
from sage.utils.metrics import mae, masked_mse, mse
from sage.utils.plotting import INK, INK_2, MODEL_COLORS, MUTED, SHADE, apply_style, plt, save
from sage.utils.seed import resolve_device, set_seed
from sage.utils.trainer import Trainer

# (label, factory model name, router)
MODELS = [
    ("mamba_only", "mamba", None),
    ("transformer_only", "transformer", None),
    ("sage_length_based", "sage_ts", "length_based"),
    ("sage_wavelet_only", "sage_ts", "wavelet_only"),
    ("sage_learned", "sage_ts", "learned"),
]
SHORT_NAMES = {"mamba_only": "Mamba", "transformer_only": "Transf.", "sage_length_based": "SAGE\nlength",
               "sage_wavelet_only": "SAGE\nwavelet", "sage_learned": "SAGE\nlearned"}
REF = "ref_spike_blind"
TASKS = ("A", "B")
BURSTY_THRESHOLD = 10.0  # patches with burstiness >= this count as "bursty" in the gate diagnostic


# ---------------------------------------------------------------------------- data
def make_datasets(task: str, cfg: dict) -> dict[str, SyntheticDataset]:
    """Train/val/test datasets for one task from the ``synthetic`` config section."""
    sc, d = cfg["synthetic"], cfg["data"]
    common = dict(L=d["L"], H=d["H"], seed=sc["data_seed"], n_series=sc["n_series"], n_val=sc["n_val"],
                  n_test=sc["n_test"], series_len=sc["series_len"])
    return {
        "train": SyntheticDataset(task, "train", window_stride=sc["train_stride"], **common),
        "val": SyntheticDataset(task, "val", window_stride=sc["val_stride"], **common),
        "test": SyntheticDataset(task, "test", window_stride=sc["test_stride"], **common),
    }


def example_indices(test: SyntheticDataset, n: int = 2) -> list[int]:
    """Deterministic example windows: spike in the horizon (A) or echo-only windows (B)."""
    if test.task == "B":
        cand = np.flatnonzero(echo_only_windows(test))
    else:
        cand = np.array([i for i in range(len(test)) if test[i][2][10:-10].any()])
    picks = np.linspace(0, len(cand) - 1, n + 2)[1:-1].round().astype(int)
    return [int(cand[p]) for p in picks]


def test_targets(test: SyntheticDataset) -> dict[str, np.ndarray | torch.Tensor]:
    """Targets, masks and the spike-blind reference forecast for every test window."""
    ys, masks = zip(*[(test[i][1], test[i][2]) for i in range(len(test))])
    return {
        "y": torch.stack(ys),
        "mask": torch.stack(masks),
        "calm": torch.from_numpy(test.calm_masks()),
        "echo_only": echo_only_windows(test) if test.task == "B" else None,
        "blind": torch.from_numpy(np.stack([test.spike_blind_forecast(i) for i in range(len(test))])),
    }


def compute_metrics(pred: torch.Tensor, t: dict) -> dict[str, float]:
    """All reported metrics for predictions (N, H, 1) against ``test_targets`` output."""
    y, mask, calm = t["y"], t["mask"], t["calm"]
    split = masked_mse(pred, y, mask, calm_mask=calm)
    out = {"overall_mse": mse(pred, y), "overall_mae": mae(pred, y), "spike_mse": split["spike"],
           "calm_mse": split["calm"]}
    if t["echo_only"] is not None:
        eo = torch.from_numpy(t["echo_only"])
        out["echo_only_mse"] = mse(pred[eo], y[eo])
        out["echo_only_spike_mse"] = masked_mse(pred[eo], y[eo], mask[eo])["spike"]
        out["n_echo_only"] = int(eo.sum())
    return out


# ---------------------------------------------------------------------------- one run
def run_job(job: dict) -> dict:
    """Train one (task, model, seed), evaluate on test, save outputs. Runs in a worker process."""
    torch.set_num_threads(job["threads"])
    cfg, task, label, seed = job["cfg"], job["task"], job["label"], job["seed"]
    run_dir = Path(job["run_dir"])
    tag = f"{task}/{label}/s{seed}"
    set_seed(seed)
    ds = make_datasets(task, cfg)
    bs = cfg["data"]["batch_size"]
    train_dl = DataLoader(ds["train"], batch_size=bs, shuffle=True)
    val_dl = DataLoader(ds["val"], batch_size=bs)
    test_dl = DataLoader(ds["test"], batch_size=bs)
    device = resolve_device(job["device"])
    model = build_model(job["model"], cfg["data"]["L"], cfg["data"]["H"], cfg["model"], router=job["router"],
                        sage_cfg=cfg["sage"], seed=seed)
    tr = cfg["train"]
    log_path = run_dir / "train.log"
    run_dir.mkdir(parents=True, exist_ok=True)

    def log(s: str) -> None:
        print(f"[{tag}] {s}", flush=True)
        with open(log_path, "a") as f:
            f.write(s + "\n")

    trainer = Trainer(model, device, run_dir, max_epochs=tr["max_epochs"], lr=tr["lr"],
                      weight_decay=tr["weight_decay"], grad_clip=tr["grad_clip"], patience=tr["patience"],
                      lr_patience=tr["lr_patience"], lr_factor=tr["lr_factor"],
                      max_train_batches=tr["max_train_batches"], log=log)
    trainer.resume()
    t0 = time.perf_counter()
    history = trainer.fit(train_dl, val_dl)

    model.eval()
    preds, gates, bursts = [], [], []
    with torch.no_grad():
        for x, _, _ in test_dl:
            x = x.to(device)
            if job["model"] == "sage_ts":
                p, aux = model(x, return_aux=True)
                gates.append(aux["gates"][-1].cpu())
                bursts.append(aux["burstiness"].cpu())
            else:
                p = model(x)
            preds.append(p.cpu())
    pred = torch.cat(preds)
    t = test_targets(ds["test"])
    res = {"task": task, "model": label, "seed": seed, "params": count_parameters(model),
           "best_val_mse": trainer.best_val, "epochs_run": len(history),
           "sec_per_epoch": float(np.mean([h["sec_per_epoch"] for h in history])) if history else float("nan"),
           "train_sec": time.perf_counter() - t0, **compute_metrics(pred, t)}
    if gates:
        g, b = torch.cat(gates), torch.cat(bursts)
        hi = b >= BURSTY_THRESHOLD
        res["gate_bursty"] = g[hi].mean().item() if hi.any() else float("nan")
        res["gate_calm"] = g[~hi].mean().item()
    ex = job["examples"]
    torch.save({"idx": ex, "pred": pred[ex]}, run_dir / "examples.pt")
    (run_dir / "result.json").write_text(json.dumps(res, indent=2))
    log(f"done: overall {res['overall_mse']:.4f} spike {res['spike_mse']:.4f} calm {res['calm_mse']:.4f}")
    return res


# ---------------------------------------------------------------------------- reporting
METRIC_COLS = ["overall_mse", "overall_mae", "spike_mse", "calm_mse", "echo_only_mse", "echo_only_spike_mse"]


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over seeds per (task, model), in a fixed model order."""
    order = [m[0] for m in MODELS] + [REF]
    cols = [c for c in METRIC_COLS + ["gate_bursty", "gate_calm", "params", "epochs_run", "sec_per_epoch"]
            if c in runs]
    g = runs.groupby(["task", "model"])
    agg = g[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg["n_seeds"] = g.size()
    agg = agg.reset_index()
    agg["_o"] = agg["model"].map({m: i for i, m in enumerate(order)})
    return agg.sort_values(["task", "_o"]).drop(columns="_o").reset_index(drop=True)


def fmt(m: float, s: float) -> str:
    """'mean +/- std' with NaN-safe formatting."""
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "-"
    return f"{m:.4f}" if (s is None or math.isnan(s) or s == 0) else f"{m:.4f} +/- {s:.4f}"


def print_table(agg: pd.DataFrame) -> None:
    """Console table per task."""
    for task in TASKS:
        sub = agg[agg.task == task]
        if sub.empty:
            continue
        cols = ["overall_mse", "spike_mse", "calm_mse"] + (["echo_only_mse", "echo_only_spike_mse"] if task == "B" else [])
        names = {"overall_mse": "overall MSE", "spike_mse": "spike-win MSE" if task == "A" else "echo-win MSE",
                 "calm_mse": "calm MSE", "echo_only_mse": "echo-only wins MSE", "echo_only_spike_mse": "  (echo steps)"}
        print(f"\nTask {task} ({'periodic spike' if task == 'A' else 'spike echo'}), mean +/- std over seeds")
        header = f"{'model':<20}" + "".join(f"{names[c]:>22}" for c in cols)
        print(header)
        print("-" * len(header))
        for _, r in sub.iterrows():
            print(f"{r['model']:<20}" + "".join(f"{fmt(r[c + '_mean'], r[c + '_std']):>22}" for c in cols))
        if "gate_bursty_mean" in sub:
            gs = sub.dropna(subset=["gate_bursty_mean"])
            if not gs.empty:
                print("  mean last-layer gate (1 = transformer) on bursty / calm test patches: " + ", ".join(
                    f"{r['model']} {r['gate_bursty_mean']:.2f}/{r['gate_calm_mean']:.2f}" for _, r in gs.iterrows()))


def plot_bars(agg: pd.DataFrame, path: Path) -> None:
    """Spike-window error per model with seed std error bars; spike-blind reference as a line."""
    panels = [("A", "spike_mse", "Task A: spike-window MSE"),
              ("B", "spike_mse", "Task B: echo-window MSE"),
              ("B", "echo_only_mse", "Task B: MSE on echo-only windows")]
    labels = [m[0] for m in MODELS]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (task, col, title) in zip(axes, panels):
        sub = agg[agg.task == task].set_index("model")
        present = [m for m in labels if m in sub.index]
        means = [sub.loc[m, f"{col}_mean"] for m in present]
        stds = [0 if pd.isna(sub.loc[m, f"{col}_std"]) else sub.loc[m, f"{col}_std"] for m in present]
        xs = np.arange(len(present))
        ax.bar(xs, means, yerr=stds, width=0.7, color=[MODEL_COLORS[m] for m in present],
               edgecolor="#fcfcfb", linewidth=2, error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 3})
        if REF in sub.index:
            ref = sub.loc[REF, f"{col}_mean"]
            ax.axhline(ref, color=INK, lw=1, ls="--")
            ax.text(len(present) - 0.5, ref, " spike-blind\n reference", va="center", ha="left", fontsize=7.5,
                    color=INK_2)
        for x, m in zip(xs, means):
            ax.text(x, m, f"{m:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK_2)
        ax.set_xticks(xs, [SHORT_NAMES[p] for p in present], fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlim(-0.6, len(present) + 0.9)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("MSE (lower is better)")
    fig.suptitle("Synthetic spike forecasting: error on spike steps (mean ± std over seeds)", x=0.01, ha="left",
                 fontsize=11, color=INK)
    save(fig, path)


def plot_examples(cfg: dict, run_root: Path, path: Path, seed: int = 0) -> None:
    """Truth vs each model's forecast (given seed) on 2 test windows per task; spike region shaded."""
    L, H = cfg["data"]["L"], cfg["data"]["H"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.4), gridspec_kw={"hspace": 0.45, "wspace": 0.12})
    ctx = 128
    for r, task in enumerate(TASKS):
        test = make_datasets(task, cfg)["test"]
        for c in range(2):
            ax = axes[r, c]
            preds = {}
            idx = None
            for label, _, _ in MODELS:
                f = run_root / f"{task}_{label}_s{seed}" / "examples.pt"
                if f.exists():
                    ex = torch.load(f, weights_only=False)
                    idx = ex["idx"][c]
                    preds[label] = ex["pred"][c][:, 0].numpy()
            if idx is None:
                ax.set_visible(False)
                continue
            x, y, m = test[idx]
            tx, ty = np.arange(-ctx, 0), np.arange(H)
            mm = np.concatenate([[False], m.numpy(), [False]]).astype(int)
            for a, b in zip(np.flatnonzero(np.diff(mm) == 1), np.flatnonzero(np.diff(mm) == -1)):
                ax.axvspan(a - 0.5, b - 0.5, color=SHADE, alpha=0.25, lw=0)
            ax.plot(tx, x[-ctx:, 0].numpy(), color=MUTED, lw=1.0)
            ax.plot(ty, y[:, 0].numpy(), color=INK, lw=1.6, label="truth")
            for label, p in preds.items():
                ax.plot(ty, p, color=MODEL_COLORS[label], lw=1.3, label=label)
            ax.axvline(0, color=INK_2, lw=0.8, ls="--")
            kind = "periodic spike" if task == "A" else "echo-only window"
            ax.set_title(f"Task {task}, {kind} (test window {idx})", loc="left", fontsize=10)
            ax.set_xlim(-ctx, H)
    axes[1, 0].set_xlabel("time relative to forecast origin (grey = end of lookback)")
    axes[1, 1].set_xlabel("time relative to forecast origin (grey = end of lookback)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=len(labels), bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"Forecasts on test windows (seed {seed}); shaded = spike mask", x=0.01, ha="left", fontsize=11)
    save(fig, path)


# ---------------------------------------------------------------------------- main
def main() -> None:
    """Schedule all runs (skipping finished ones), then aggregate, print and plot."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/synthetic.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    p.add_argument("--models", nargs="+", default=[m[0] for m in MODELS], choices=[m[0] for m in MODELS])
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--workers", type=int, default=5, help="parallel training processes")
    p.add_argument("--threads", type=int, default=2, help="torch threads per worker")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true", help="1 epoch x 3 batches, seed 0, into <out>/quick")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--force", action="store_true", help="retrain runs that already have result.json")
    args = p.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    if args.quick:
        cfg["train"].update(max_epochs=1, max_train_batches=3)
        cfg["synthetic"].update(val_stride=100, test_stride=25)
        args.seeds, out = [0], out / "quick"
    run_root = out / "synthetic_runs"
    figs = out / "figs"
    device = resolve_device(args.device)
    if device.type == "cuda":
        args.workers = 1

    if not args.plot_only:
        examples = {task: example_indices(make_datasets(task, cfg)["test"]) for task in args.tasks}
        jobs = []
        for task in args.tasks:
            for label, model, router in MODELS:
                if label not in args.models:
                    continue
                for seed in args.seeds:
                    run_dir = run_root / f"{task}_{label}_s{seed}"
                    if (run_dir / "result.json").exists() and not args.force:
                        continue
                    jobs.append({"cfg": copy.deepcopy(cfg), "task": task, "label": label, "model": model,
                                 "router": router, "seed": seed, "run_dir": str(run_dir), "device": args.device,
                                 "threads": args.threads, "examples": examples[task]})
        jobs.sort(key=lambda j: j["model"] != "sage_ts")  # slowest first for load balance
        print(f"{len(jobs)} runs to do on {device} with {args.workers} workers x {args.threads} threads")
        t0 = time.perf_counter()
        if jobs:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as ex:
                futs = {ex.submit(run_job, j): j for j in jobs}
                for n, fut in enumerate(as_completed(futs), 1):
                    r = fut.result()
                    print(f"=== [{n}/{len(jobs)}] {r['task']}/{r['model']}/s{r['seed']} finished "
                          f"({(time.perf_counter() - t0) / 60:.1f} min elapsed)", flush=True)

    rows = [json.loads(f.read_text()) for f in sorted(run_root.glob("*/result.json"))]
    if not rows:
        raise SystemExit(f"no results under {run_root}")
    runs = pd.DataFrame(rows)
    for task in sorted(runs.task.unique()):
        ref = compute_metrics(test_targets(make_datasets(task, cfg)["test"])["blind"],
                              test_targets(make_datasets(task, cfg)["test"]))
        runs = pd.concat([runs, pd.DataFrame([{"task": task, "model": REF, "seed": -1, **ref}])], ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "synthetic_runs.csv", index=False)
    agg = aggregate(runs)
    agg.to_csv(out / "synthetic_results.csv", index=False)
    print_table(agg)
    apply_style()
    plot_bars(agg, figs / "synthetic_spike_mse.png")
    plot_examples(cfg, run_root, figs / "synthetic_forecast_examples.png", seed=min(args.seeds))
    print(f"\nsaved {out / 'synthetic_results.csv'}, {out / 'synthetic_runs.csv'}, "
          f"{figs / 'synthetic_spike_mse.png'}, {figs / 'synthetic_forecast_examples.png'}")


if __name__ == "__main__":
    main()

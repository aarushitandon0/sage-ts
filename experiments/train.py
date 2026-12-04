"""Train and evaluate any forecaster (baselines or SAGE-TS variants) on any supported dataset.

Usage:
    python experiments/train.py --config configs/tiny.yaml --dataset ETTh1 --model mamba
    python experiments/train.py --config configs/tiny.yaml --dataset ETTh1 --model sage_ts --router wavelet_only
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sage.data.ett import dataset_names, get_loaders
from sage.models.factory import build_model, calibrate_model, canonical_name, run_label
from sage.models.sage_ts import ROUTER_TYPES
from sage.models.layers import count_parameters
from sage.utils.config import load_config
from sage.utils.seed import resolve_device, set_seed
from sage.utils.trainer import Trainer


def parse_args() -> argparse.Namespace:
    """CLI arguments; --L/--H override the config."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset", choices=dataset_names(), default="ETTh1")
    p.add_argument("--model", default="mamba", help="mamba | transformer | sage_ts | dlinear (aliases mamba_only, ...)")
    p.add_argument("--router", choices=ROUTER_TYPES, default=None, help="router type for sage_ts")
    p.add_argument("--L", type=int, default=None)
    p.add_argument("--H", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--out", default=None, help="run directory (default results/runs/<auto name>)")
    p.add_argument("--resume", action="store_true", help="resume from <out>/last.pt")
    return p.parse_args()


def main() -> None:
    """Train, pick best by val MSE, report test MSE/MAE on the normalised scale."""
    args = parse_args()
    t_start = time.perf_counter()
    cfg = load_config(args.config)
    L = args.L or cfg["data"]["L"]
    H = args.H or cfg["data"]["H"]
    name = canonical_name(args.model)
    if name != "sage_ts" and args.router is not None:
        raise SystemExit("--router only applies to --model sage_ts")
    label = run_label(name, args.router)
    out = Path(args.out or f"results/runs/{args.dataset}_{label}_L{L}_H{H}_s{args.seed}")
    device = resolve_device(args.device)
    set_seed(args.seed)

    train_dl, val_dl, test_dl = get_loaders(
        args.dataset, L, H, cfg["data"]["batch_size"], cfg["data"]["num_workers"], max_rows=cfg["data"]["max_rows"]
    )
    model = build_model(name, L, H, cfg["model"], router=args.router, sage_cfg=cfg["sage"], seed=args.seed)
    router_c = calibrate_model(model, train_dl.dataset)  # train split only
    if router_c is not None:
        print(f"router centre c calibrated on train: {router_c:.3f}")
    n_params = count_parameters(model)
    print(f"{label} on {args.dataset} L={L} H={H} seed={args.seed} device={device} | params {n_params:,}")
    print(f"windows: train {len(train_dl.dataset)} val {len(val_dl.dataset)} test {len(test_dl.dataset)}")

    tr = cfg["train"]
    trainer = Trainer(
        model, device, out, max_epochs=tr["max_epochs"], lr=tr["lr"], weight_decay=tr["weight_decay"],
        grad_clip=tr["grad_clip"], patience=tr["patience"], lr_patience=tr["lr_patience"],
        lr_factor=tr["lr_factor"], max_train_batches=tr["max_train_batches"],
    )
    if args.resume:
        trainer.resume()
    history = trainer.fit(train_dl, val_dl)
    test = trainer.evaluate(test_dl)
    result = {
        "dataset": args.dataset, "model": label, "L": L, "H": H, "seed": args.seed,
        "params": n_params, "best_val_mse": trainer.best_val, "test_mse": test["mse"], "test_mae": test["mae"],
        "epochs_run": len(history),
        "sec_per_epoch": sum(h["sec_per_epoch"] for h in history) / max(len(history), 1),
        "peak_mem_mb": max((h["peak_mem_mb"] for h in history), default=float("nan")),
        "wall_sec": time.perf_counter() - t_start, "config": cfg,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"TEST (normalised scale) mse {test['mse']:.4f} mae {test['mae']:.4f} | total {result['wall_sec']:.1f}s")


if __name__ == "__main__":
    main()

"""Resumable experiment grid: every finished run appends one row to ``<results-dir>/results.csv``.

A run is identified by (dataset, model, router, variant tags, L, H, seed). Finished runs are skipped on
restart; an interrupted run restarts from scratch, or continues from ``ckpt/<run_id>/last.pt`` with
--resume. The grid (cross product plus one-off ``extra`` runs) lives in the config's ``grid`` section.
A ``grid.models`` entry may carry variant tags joined by ``+`` (``transformer_only+lin``,
``sage_ts+lin+pm``; see sage/models/factory.py); ``extra`` variants use table labels
(``sage_wavelet_prior_lin``).

``--protocol <json>`` overrides ``train`` and ``model`` keys of the config with a protocol selected by
``experiments/select_by_val.py`` (a protocol may not change the grid).

Usage:
    python experiments/run_grid.py --config configs/midsem.yaml --device cuda
    python experiments/run_grid.py --config configs/midsem.yaml --dry-run
    python experiments/run_grid.py --config configs/midsem.yaml --filter ETTh1,sage_learned,H96
    python experiments/run_grid.py --config configs/tiny_grid.yaml --results-dir results/tiny_grid --device cpu
    python experiments/run_grid.py --config configs/final_small.yaml --protocol <dir>/selected_protocol.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
import time
import traceback
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import torch

from sage.data.ett import get_loaders, split_borders
from sage.models.factory import build_model, calibrate_model, check_tags, run_label
from sage.models.layers import count_parameters
from sage.models.sage_ts import ROUTER_TYPES
from sage.utils.checkpoint import split_label, split_tags
from sage.utils.config import load_config
from sage.utils.seed import resolve_device, set_seed
from sage.utils.trainer import Trainer

FIELDS = [
    "run_id", "dataset", "model", "router", "L", "H", "seed", "mse", "mae", "params", "sec_per_epoch",
    "peak_mem_mb", "epochs_run", "best_val_mse", "wall_sec", "device", "tags",
]
TIMING_ROWS = 2000  # dry-run timing: tiny data slice (as configs/tiny.yaml), full model size


@dataclass(frozen=True)
class RunSpec:
    """One grid cell. ``router`` is None for the single-expert baselines; ``tags`` are variant tags."""

    dataset: str
    model: str
    router: str | None
    L: int
    H: int
    seed: int
    tags: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        """Table label, e.g. ``mamba_only``, ``sage_learned`` or ``sage_wavelet_prior_lin_pm``."""
        return run_label(self.model, self.router, self.tags)

    @property
    def run_id(self) -> str:
        """Unique id used for the checkpoint directory and the CSV key."""
        return f"{self.dataset}_{self.label}_L{self.L}_H{self.H}_s{self.seed}"


def build_specs(cfg: dict) -> list[RunSpec]:
    """Expand the config's ``grid`` section into an ordered, de-duplicated list of runs.

    Seeds are the outermost loop so a partially finished grid always contains complete seeds first;
    ``extra`` one-off runs come last.

    Args:
        cfg: Loaded config (see :func:`sage.utils.config.load_config`).

    Returns:
        List of :class:`RunSpec`.
    """
    g = cfg["grid"]
    variants: list[tuple[str, str | None, tuple[str, ...]]] = []
    for entry in g["models"]:
        m, *tags = entry.split("+")
        tags = check_tags(m, tags)
        if m == "sage_ts":
            variants += [("sage_ts", r, tags) for r in g["routers"]]
        else:
            variants.append((m, None, tags))
    specs = [
        RunSpec(d, m, r, L, H, s, t)
        for s in g["seeds"] for d in g["datasets"] for L in g["L"] for H in g["H"] for m, r, t in variants
    ]
    for e in g["extra"]:
        for s in e["seeds"]:
            for label in e["variants"]:
                m, r = split_label(label)
                specs.append(RunSpec(e["dataset"], m, r, e["L"], e["H"], s, check_tags(m, split_tags(label)[1])))
    for s in specs:
        if s.router is not None and s.router not in ROUTER_TYPES:
            raise ValueError(f"unknown router {s.router!r} in grid")
    return list(dict.fromkeys(specs))


def filter_specs(specs: list[RunSpec], expr: str | None) -> list[RunSpec]:
    """Keep runs whose ``run_id`` matches every comma-separated term (substring or glob, AND-ed).

    Example: ``ETTh1,sage_learned,H96`` selects the ETTh1 learned-router runs with H=96.
    """
    if not expr:
        return specs
    terms = [t.strip() for t in expr.split(",") if t.strip()]
    return [s for s in specs if all(fnmatch(s.run_id, f"*{t}*") for t in terms)]


# ---------------------------------------------------------------------------- results.csv
def read_done(csv_path: Path) -> set[str]:
    """Run ids already present in the results file."""
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="") as f:
        return {row["run_id"] for row in csv.DictReader(f)}


def append_row(csv_path: Path, row: dict) -> None:
    """Append one result row (writing the header first if needed) and flush it to disk.

    An existing file keeps its own header (files written before the ``tags`` column existed stay
    readable); a row whose non-empty value has no column in that header is refused, never dropped.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists() or csv_path.stat().st_size == 0
    fields = FIELDS
    if not new:
        with open(csv_path, newline="") as f:
            fields = next(csv.reader(f))
        lost = [k for k in FIELDS if k not in fields and row.get(k) not in ("", None)]
        if lost:
            raise ValueError(f"{csv_path} has no column for {lost}; write this grid to a new results dir")
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({k: row[k] for k in fields})
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


# ---------------------------------------------------------------------------- one run
def run_one(spec: RunSpec, cfg: dict, device, results_dir: Path, resume: bool) -> dict:
    """Train one run (best/last checkpoints under ``ckpt/<run_id>/``), then evaluate on the test split.

    Args:
        spec: The run.
        cfg: Loaded config.
        device: ``torch.device``.
        results_dir: Root results directory.
        resume: Continue from ``last.pt`` if it exists.

    Returns:
        A CSV row dict (:data:`FIELDS`); test metrics are on the normalised scale.
    """
    t0 = time.perf_counter()
    ckpt_dir = results_dir / "ckpt" / spec.run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    set_seed(spec.seed)
    train_dl, val_dl, test_dl = get_loaders(
        spec.dataset, spec.L, spec.H, cfg["data"]["batch_size"], cfg["data"]["num_workers"],
        max_rows=cfg["data"]["max_rows"],
    )
    model = build_model(spec.model, spec.L, spec.H, cfg["model"], router=spec.router, sage_cfg=cfg["sage"],
                        seed=spec.seed, tags=spec.tags)
    router_c = calibrate_model(model, train_dl.dataset)  # train split only; None for most models
    n_params = count_parameters(model)
    (ckpt_dir / "meta.json").write_text(json.dumps({
        "router_c": router_c,
        "run_id": spec.run_id, "dataset": spec.dataset, "model": spec.model, "router": spec.router,
        "tags": list(spec.tags), "L": spec.L, "H": spec.H, "seed": spec.seed, "model_cfg": cfg["model"],
        "sage_cfg": cfg["sage"], "train_cfg": cfg["train"], "max_rows": cfg["data"]["max_rows"],
    }, indent=2))
    tr = cfg["train"]
    trainer = Trainer(
        model, device, ckpt_dir, max_epochs=tr["max_epochs"], lr=tr["lr"], weight_decay=tr["weight_decay"],
        grad_clip=tr["grad_clip"], patience=tr["patience"], lr_patience=tr["lr_patience"],
        lr_factor=tr["lr_factor"], max_train_batches=tr["max_train_batches"],
    )
    if resume:
        trainer.resume()
    history = trainer.fit(train_dl, val_dl)
    test = trainer.evaluate(test_dl)
    return {
        "run_id": spec.run_id, "dataset": spec.dataset, "model": spec.model, "router": spec.router or "",
        "L": spec.L, "H": spec.H, "seed": spec.seed, "mse": test["mse"], "mae": test["mae"], "params": n_params,
        "sec_per_epoch": sum(h["sec_per_epoch"] for h in history) / max(len(history), 1),
        "peak_mem_mb": max((h["peak_mem_mb"] for h in history), default=float("nan")),
        "epochs_run": len(history), "best_val_mse": trainer.best_val, "wall_sec": time.perf_counter() - t0,
        "device": str(device), "tags": "+".join(spec.tags),
    }


# ---------------------------------------------------------------------------- dry run
def split_windows(dataset: str, L: int, H: int, max_rows: int | None = None) -> tuple[int, int]:
    """Number of (train, val) windows for a dataset/lookback/horizon."""
    b = split_borders(dataset, L, max_rows)
    n = {k: (e - s) - L - H + 1 for k, (s, e) in b.items()}
    return n["train"], n["val"]


def measure_tiny_epoch(spec: RunSpec, cfg: dict, device, n_batches: int = 3) -> tuple[float, float]:
    """Time the tiny data slice (first 2000 rows) at the *full* model size.

    Runs ``n_batches`` training steps (after one warm-up step) and ``n_batches`` eval batches.

    Returns:
        (train seconds per window, eval seconds per window).
    """
    set_seed(spec.seed)
    train_dl, val_dl, _ = get_loaders(spec.dataset, spec.L, spec.H, cfg["data"]["batch_size"], 0, max_rows=TIMING_ROWS)
    model = build_model(spec.model, spec.L, spec.H, cfg["model"], router=spec.router, sage_cfg=cfg["sage"],
                        seed=spec.seed, tags=spec.tags)
    with tempfile.TemporaryDirectory() as tmp:
        tr = cfg["train"]
        trainer = Trainer(model, device, tmp, max_epochs=1, lr=tr["lr"], patience=tr["patience"], log=lambda _: None)
        batches = [b for _, b in zip(range(n_batches + 1), train_dl)]

        def sync() -> None:
            if device.type == "cuda":
                torch.cuda.synchronize()

        trainer.model.train()
        secs = []
        for x, y in batches:
            t0 = time.perf_counter()
            loss = trainer._loss(x.to(device), y.to(device))
            trainer.optimizer.zero_grad()
            loss.backward()
            trainer.optimizer.step()
            sync()
            secs.append(time.perf_counter() - t0)
        train_per_window = sum(secs[1:]) / sum(len(x) for x, _ in batches[1:])  # first step is warm-up
        n_eval = 0
        t0 = time.perf_counter()
        for _, (x, y) in zip(range(n_batches), val_dl):
            trainer.model.eval()
            with torch.no_grad():
                trainer.model(x.to(device))
            sync()
            n_eval += len(x)
        return train_per_window, (time.perf_counter() - t0) / n_eval


def dry_run(specs: list[RunSpec], done: set[str], cfg: dict, device, results_dir: Path) -> None:
    """Print run counts and an estimated wall time.

    Per (model, L) a few batches on the tiny data slice are timed at full model size; the per-window
    times are scaled to the real train/val window counts. Assumes every run uses all ``max_epochs``
    (early stopping shortens real runs, so this is an upper bound). The estimate is for ``device``.
    """
    todo = [s for s in specs if s.run_id not in done]
    print(f"{len(specs)} runs selected, {len(specs) - len(todo)} already in results.csv, {len(todo)} to run")
    cache_path = results_dir / "tiny_timing.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    max_epochs = cfg["train"]["max_epochs"]
    total = 0.0
    per_label: dict[str, float] = {}
    for s in todo:
        key = f"{device}|{s.model}|{s.router or ''}|L{s.L}" + ("|" + "+".join(s.tags) if s.tags else "")
        if key not in cache:
            print(f"  timing tiny batches: {s.label} L={s.L} on {device} ...", flush=True)
            cache[key] = measure_tiny_epoch(s, cfg, device)
            results_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, indent=2))
        tr_w, ev_w = cache[key]
        n_tr, n_val = split_windows(s.dataset, s.L, s.H, cfg["data"]["max_rows"])
        sec_epoch = tr_w * n_tr + ev_w * n_val
        total += sec_epoch * max_epochs
        per_label[s.label] = per_label.get(s.label, 0.0) + sec_epoch * max_epochs
    for label, sec in sorted(per_label.items()):
        print(f"  {label:20s} {sec / 3600:6.2f} h")
    print(f"estimated upper bound (all {max_epochs} epochs, no early stop) on {device}: {total / 3600:.2f} hours")


# ---------------------------------------------------------------------------- protocol
def apply_protocol(cfg: dict, protocol: dict) -> dict:
    """Return a copy of ``cfg`` with a selected training protocol applied.

    Args:
        cfg: Loaded config.
        protocol: ``{"train": {...}, "model": {...}}``; only existing keys of those two sections.

    Raises:
        KeyError: another section, or a key the config does not have.
    """
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in cfg.items()}
    for section, values in protocol.items():
        if section not in ("train", "model"):
            raise KeyError(f"a protocol may only set 'train' and 'model' keys, got section {section!r}")
        unknown = set(values) - set(cfg[section])
        if unknown:
            raise KeyError(f"unknown keys {sorted(unknown)} in protocol section {section!r}")
        out[section].update(values)
    return out


# ---------------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    """CLI arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/midsem.yaml")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run from ckpt/<run_id>/last.pt")
    p.add_argument("--dry-run", action="store_true", help="print run count and estimated hours, then exit")
    p.add_argument("--filter", default=None, help="comma-separated terms, all must occur in the run id (e.g. ETTh1,sage_learned,H96)")
    p.add_argument("--protocol", default=None, help="selected_protocol.json from experiments/select_by_val.py")
    return p.parse_args()


def main() -> None:
    """Run every selected, unfinished grid cell in order, appending a row per finished run."""
    args = parse_args()
    cfg = load_config(args.config)
    if args.protocol:
        proto = json.loads(Path(args.protocol).read_text())
        cfg = apply_protocol(cfg, proto["overrides"])
        print(f"protocol {proto['name']}: {proto['overrides']}", flush=True)
    device = resolve_device(args.device)
    results_dir = Path(args.results_dir)
    csv_path = results_dir / "results.csv"
    specs = filter_specs(build_specs(cfg), args.filter)
    done = read_done(csv_path)
    if args.dry_run:
        dry_run(specs, done, cfg, device, results_dir)
        return
    todo = [s for s in specs if s.run_id not in done]
    print(f"{len(specs)} runs selected, {len(specs) - len(todo)} done, {len(todo)} to run on {device}", flush=True)
    failed: list[str] = []
    for i, spec in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {spec.run_id}", flush=True)
        try:
            row = run_one(spec, cfg, device, results_dir, args.resume)
        except Exception:  # keep the grid going; the run stays unfinished and is retried next time
            traceback.print_exc()
            failed.append(spec.run_id)
            continue
        append_row(csv_path, row)
        print(f"    done: test mse {row['mse']:.4f} mae {row['mae']:.4f} ({row['wall_sec']:.0f}s)", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} run(s) failed: {failed}")


if __name__ == "__main__":
    main()

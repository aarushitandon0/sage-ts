"""Rebuild a trained model from a run directory (used by the figure script and the demo app).

A run directory holds ``best.pt`` plus either ``meta.json`` (written by ``run_grid.py`` and
``export_demo_assets.py``) or ``metrics.json`` (written by ``train.py``). Both record the dataset,
model label, L, H, seed and the model/sage config sections, so no other flags are needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from sage.models.factory import VARIANT_TAGS, build_model, canonical_name
from sage.utils.config import DEFAULTS


def split_tags(label: str) -> tuple[str, tuple[str, ...]]:
    """Split trailing variant tags off a label: ``sage_wavelet_prior_lin_pm`` -> (``sage_wavelet_prior``, (``lin``, ``pm``))."""
    tags: list[str] = []
    for t in reversed(VARIANT_TAGS):  # tags appear in canonical order, so strip from the end
        if label.endswith(f"_{t}"):
            label, tags = label[: -len(t) - 1], [t] + tags
    return label, tuple(tags)


def split_label(label: str) -> tuple[str, str | None]:
    """Inverse of ``run_label`` without tags: ``sage_learned`` -> (``sage_ts``, ``learned``),
    ``mamba_only`` -> (``mamba_only``, None); variant tags (``_lin``, ``_pm``) are ignored (see :func:`split_tags`)."""
    label = split_tags(label)[0]
    if label.startswith("sage_") and label != "sage_ts":
        return "sage_ts", label[len("sage_"):]
    return canonical_name(label), None


def read_meta(path: str | Path) -> tuple[dict, Path]:
    """Read run metadata next to a checkpoint.

    Args:
        path: A run directory or a ``.pt`` file inside one.

    Returns:
        (meta dict with keys dataset, model, router, L, H, seed, model_cfg, sage_cfg, max_rows; checkpoint file path).
    """
    path = Path(path)
    run_dir, ckpt = (path.parent, path) if path.suffix == ".pt" else (path, path / "best.pt")
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint {ckpt} not found")
    if (run_dir / "meta.json").exists():
        return json.loads((run_dir / "meta.json").read_text()), ckpt
    if (run_dir / "metrics.json").exists():
        m = json.loads((run_dir / "metrics.json").read_text())
        model, router = split_label(m["model"])
        cfg = m["config"]
        return {
            "dataset": m["dataset"], "model": model, "router": router, "L": m["L"], "H": m["H"], "seed": m["seed"],
            "model_cfg": cfg["model"], "sage_cfg": cfg["sage"], "max_rows": cfg["data"].get("max_rows"),
        }, ckpt
    raise FileNotFoundError(f"no meta.json or metrics.json next to {ckpt}")


def load_run_model(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    """Build the model described by the run metadata and load its weights (eval mode).

    Args:
        path: Run directory or ``.pt`` file (``best.pt`` by default inside a directory).
        device: Target device.

    Returns:
        (model in eval mode, meta dict).
    """
    meta, ckpt = read_meta(path)
    model = build_model(
        meta["model"], meta["L"], meta["H"], meta.get("model_cfg") or DEFAULTS["model"], router=meta.get("router"),
        sage_cfg=meta.get("sage_cfg") or DEFAULTS["sage"], seed=meta.get("seed", 0), tags=tuple(meta.get("tags") or ()),
    )
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
    return model.to(device).eval(), meta

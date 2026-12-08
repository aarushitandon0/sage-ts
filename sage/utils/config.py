"""YAML config loading with a fixed set of defaults."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "data": {"L": 96, "H": 96, "batch_size": 32, "num_workers": 0, "max_rows": None},
    "model": {"patch_len": 16, "stride": 8, "d_model": 128, "n_layers": 2, "d_ff": 256, "n_heads": 8, "dropout": 0.1},
    "sage": {"use_exchange": True, "ent_weight": 0.01, "ent_warmup_epochs": 2, "bal_weight": 0.01},
    "train": {
        "max_epochs": 10, "lr": 5.0e-4, "weight_decay": 1.0e-2, "grad_clip": 1.0,
        "patience": 3, "lr_patience": 1, "lr_factor": 0.5, "max_train_batches": None,
    },
    "grid": {
        "datasets": ["ETTh1", "ETTm1"], "models": ["mamba_only", "transformer_only", "sage_ts"],
        "routers": ["learned", "wavelet_only", "length_based"], "L": [96], "H": [96, 192],
        "seeds": [0, 1], "extra": [],
    },
    "synthetic": {
        "n_series": 40, "n_val": 6, "n_test": 6, "series_len": 4000, "data_seed": 0,
        "train_stride": 25, "val_stride": 25, "test_stride": 4,
    },
}


def load_config(path: str | Path | None) -> dict:
    """Load a YAML config and deep-merge it over :data:`DEFAULTS`.

    Args:
        path: YAML file, or None for pure defaults.

    Returns:
        Merged config dict with sections ``data``, ``model``, ``sage``, ``train``, ``grid``, ``synthetic``.
    """
    cfg = copy.deepcopy(DEFAULTS)
    if path is None:
        return cfg
    with open(path) as f:
        user = yaml.safe_load(f) or {}
    for section, values in user.items():
        if section not in cfg:
            raise KeyError(f"unknown config section {section!r} in {path}")
        unknown = set(values) - set(cfg[section])
        if unknown:
            raise KeyError(f"unknown keys {sorted(unknown)} in section {section!r} of {path}")
        cfg[section].update(values)
    return cfg

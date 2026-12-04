"""Build any forecaster from a model name and config sections (one code path for all scripts)."""

from __future__ import annotations

from torch import nn

from sage.models.baselines import PatchForecaster
from sage.models.dlinear import DLinear
from sage.models.sage_ts import ROUTER_TYPES, SAGETS

MODEL_ALIASES = {
    "mamba": "mamba_only",
    "mamba_only": "mamba_only",
    "transformer": "transformer_only",
    "transformer_only": "transformer_only",
    "sage": "sage_ts",
    "sage_ts": "sage_ts",
    "dlinear": "dlinear",
}


def canonical_name(model: str) -> str:
    """Map CLI aliases (``mamba``, ``transformer``, ``sage``) to canonical model names."""
    if model not in MODEL_ALIASES:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODEL_ALIASES)}")
    return MODEL_ALIASES[model]


def run_label(model: str, router: str | None = None) -> str:
    """Label used in result tables, e.g. ``mamba_only`` or ``sage_wavelet_only``."""
    name = canonical_name(model)
    return f"sage_{router}" if name == "sage_ts" else name


def build_model(
    model: str, L: int, H: int, model_cfg: dict, router: str | None = None,
    sage_cfg: dict | None = None, seed: int = 0,
) -> nn.Module:
    """Instantiate a forecaster.

    Args:
        model: ``mamba``/``mamba_only``, ``transformer``/``transformer_only``, ``sage``/``sage_ts`` or ``dlinear``.
        L: Lookback.
        H: Horizon.
        model_cfg: The ``model`` config section (patch_len, stride, d_model, n_layers, d_ff, n_heads, dropout).
        router: SAGE-TS router type (required for ``sage_ts``).
        sage_cfg: The ``sage`` config section (use_exchange, ent_weight, ent_warmup_epochs).
        seed: Run seed (fixes the eval-time mask of the random router).

    Returns:
        The model.
    """
    name = canonical_name(model)
    if name == "sage_ts":
        if router not in ROUTER_TYPES:
            raise ValueError(f"sage_ts needs --router in {ROUTER_TYPES}, got {router!r}")
        return SAGETS(L, H, router_type=router, router_seed=seed, **model_cfg, **(sage_cfg or {}))
    if name == "dlinear":
        return DLinear(L, H)
    return PatchForecaster(name.split("_")[0], L, H, **model_cfg)


def calibrate_model(model: nn.Module, train_dataset) -> float | None:
    """Data-dependent router initialisation from the TRAIN split (no-op for models that do not need it).

    Args:
        model: Any forecaster.
        train_dataset: The training dataset (items start with the lookback ``x``).

    Returns:
        The calibrated wavelet centre for ``wavelet_calibrated`` / ``wavelet_prior`` SAGE-TS, else None.
    """
    fn = getattr(model, "calibrate_router", None)
    return fn(train_dataset) if fn is not None else None

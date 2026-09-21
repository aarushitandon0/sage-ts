"""Build any forecaster from a model name and a config dict (one code path for all scripts)."""

from __future__ import annotations

from torch import nn

from sage.models.baselines import PatchForecaster

MODEL_ALIASES = {
    "mamba": "mamba_only",
    "mamba_only": "mamba_only",
    "transformer": "transformer_only",
    "transformer_only": "transformer_only",
}


def canonical_name(model: str) -> str:
    """Map CLI aliases (``mamba``, ``transformer``) to canonical model names."""
    if model not in MODEL_ALIASES:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODEL_ALIASES)}")
    return MODEL_ALIASES[model]


def build_model(model: str, L: int, H: int, model_cfg: dict) -> nn.Module:
    """Instantiate a forecaster.

    Args:
        model: ``mamba``/``mamba_only`` or ``transformer``/``transformer_only``.
        L: Lookback.
        H: Horizon.
        model_cfg: The ``model`` config section (patch_len, stride, d_model, ...).

    Returns:
        The model.
    """
    name = canonical_name(model)
    expert = name.split("_")[0]
    return PatchForecaster(expert, L, H, **model_cfg)

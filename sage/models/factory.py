"""Build any forecaster from a model name and config sections (one code path for all scripts).

Variant tags (appended to the table label as ``_<tag>``, e.g. ``sage_wavelet_calibrated_lin_pm``):
    lin  add the DLinear skip path (``sage_ts``, ``mamba_only``, ``transformer_only``)
    pm   parameter-matched SAGE-TS: shrink d_model (and d_ff in proportion) to the largest size whose
         parameter count does not exceed the larger single-expert baseline built from the same config
         (``sage_ts`` only; see :func:`param_matched_cfg`)
"""

from __future__ import annotations

from torch import nn

from sage.models.baselines import PatchForecaster
from sage.models.dlinear import DLinear
from sage.models.layers import count_parameters
from sage.models.sage_ts import ROUTER_TYPES, SAGETS

VARIANT_TAGS = ("lin", "pm")  # canonical order of tags in labels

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


def check_tags(model: str, tags: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Validate variant tags for a model and return them in canonical order.

    Raises:
        ValueError: unknown tag, ``pm`` on a model other than ``sage_ts``, or any tag on ``dlinear``.
    """
    tags = tuple(tags or ())
    unknown = set(tags) - set(VARIANT_TAGS)
    if unknown:
        raise ValueError(f"unknown variant tag(s) {sorted(unknown)}; choose from {VARIANT_TAGS}")
    name = canonical_name(model)
    if tags and name == "dlinear":
        raise ValueError("dlinear takes no variant tags")
    if "pm" in tags and name != "sage_ts":
        raise ValueError("tag 'pm' (parameter matching) only applies to sage_ts")
    return tuple(t for t in VARIANT_TAGS if t in tags)


def run_label(model: str, router: str | None = None, tags: tuple[str, ...] | list[str] = ()) -> str:
    """Label used in result tables, e.g. ``mamba_only``, ``sage_wavelet_only`` or ``sage_wavelet_prior_lin_pm``."""
    name = canonical_name(model)
    base = f"sage_{router}" if name == "sage_ts" else name
    return base + "".join(f"_{t}" for t in check_tags(name, tags))


def param_matched_cfg(L: int, H: int, model_cfg: dict, router: str, linear_skip: bool = False) -> dict:
    """Model config for a SAGE-TS no larger than the larger single expert built from ``model_cfg``.

    The target is max(params of mamba_only, transformer_only) at ``model_cfg`` (with the same
    ``linear_skip``). d_model is searched in steps of ``n_heads`` (attention needs divisibility) and d_ff
    keeps the base ratio d_ff / d_model; the largest d_model that fits is returned.

    Args:
        L: Lookback.
        H: Horizon.
        model_cfg: The ``model`` config section of the unmatched models.
        router: SAGE-TS router type (the learned routers add a few parameters).
        linear_skip: Whether the SAGE-TS (and the reference experts) use the linear skip path.

    Returns:
        A copy of ``model_cfg`` with the matched ``d_model`` and ``d_ff``.

    Raises:
        ValueError: if even the smallest size does not fit.
    """
    target = max(count_parameters(PatchForecaster(e, L, H, linear_skip=linear_skip, **model_cfg))
                 for e in ("mamba", "transformer"))
    step, ratio = model_cfg["n_heads"], model_cfg["d_ff"] / model_cfg["d_model"]
    best = None
    for d in range(step, model_cfg["d_model"] + 1, step):
        cfg = dict(model_cfg, d_model=d, d_ff=int(round(ratio * d)))
        if count_parameters(SAGETS(L, H, router_type=router, linear_skip=linear_skip, **cfg)) > target:
            break
        best = cfg
    if best is None:
        raise ValueError("no SAGE-TS size fits the single-expert parameter budget")
    return best


def build_model(
    model: str, L: int, H: int, model_cfg: dict, router: str | None = None,
    sage_cfg: dict | None = None, seed: int = 0, tags: tuple[str, ...] | list[str] = (),
    linear_skip: bool = False,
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
        tags: Variant tags (``lin``, ``pm``), see the module docstring.
        linear_skip: Same as the ``lin`` tag (convenience for callers without tags).

    Returns:
        The model.
    """
    name = canonical_name(model)
    tags = check_tags(name, tags)
    lin = linear_skip or "lin" in tags
    if name == "sage_ts":
        if router not in ROUTER_TYPES:
            raise ValueError(f"sage_ts needs --router in {ROUTER_TYPES}, got {router!r}")
        cfg = param_matched_cfg(L, H, model_cfg, router, lin) if "pm" in tags else model_cfg
        return SAGETS(L, H, router_type=router, router_seed=seed, linear_skip=lin, **cfg, **(sage_cfg or {}))
    if name == "dlinear":
        if lin:
            raise ValueError("dlinear takes no linear skip path")
        return DLinear(L, H)
    return PatchForecaster(name.split("_")[0], L, H, linear_skip=lin, **model_cfg)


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

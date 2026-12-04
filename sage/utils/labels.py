"""Table labels for runs, including variant tags (one place for tables, figures and analysis).

A label is the model name, ``sage_<router>`` for SAGE-TS, plus ``_<tag>`` for each variant tag
(``lin`` = DLinear skip path, ``pm`` = parameter-matched SAGE-TS), e.g. ``sage_wavelet_prior_lin_pm``.
"""

from __future__ import annotations

import pandas as pd

from sage.models.factory import run_label
from sage.utils.checkpoint import split_tags
from sage.utils.plotting import INK_2, MODEL_COLORS

BASE_ORDER = ["dlinear", "mamba_only", "transformer_only", "sage_learned", "sage_wavelet_only",
              "sage_length_based", "sage_random", "sage_wavelet_calibrated", "sage_wavelet_prior",
              "sage_learned_balanced"]
BASE_NAMES = {
    "dlinear": "DLinear", "mamba_only": "Mamba-only", "transformer_only": "Transformer-only",
    "sage_learned": "SAGE-TS (learned)", "sage_wavelet_only": "SAGE-TS (wavelet-only)",
    "sage_length_based": "SAGE-TS (length-based)", "sage_random": "SAGE-TS (random)",
    "sage_wavelet_calibrated": "SAGE-TS (wavelet, calibrated)", "sage_wavelet_prior": "SAGE-TS (wavelet prior)",
    "sage_learned_balanced": "SAGE-TS (learned, load-balanced)",
}
BASE_SHORT = {
    "dlinear": "DLinear", "mamba_only": "Mamba", "transformer_only": "Transformer", "sage_learned": "SAGE learned",
    "sage_wavelet_only": "SAGE wavelet", "sage_length_based": "SAGE length", "sage_random": "SAGE random",
    "sage_wavelet_calibrated": "SAGE calibrated", "sage_wavelet_prior": "SAGE prior",
    "sage_learned_balanced": "SAGE balanced",
}
TAG_NAMES = {"lin": " + linear", "pm": ", param-matched"}
TAG_SHORT = {"lin": " +lin", "pm": " pm"}
HATCHES = {(): "", ("lin",): "//", ("lin", "pm"): "xx", ("pm",): ".."}


def _tags_of(value) -> tuple[str, ...]:
    return tuple(t for t in str(value).split("+") if t) if isinstance(value, str) else ()


def frame_labels(df: pd.DataFrame) -> list[str]:
    """Labels for the rows of a results table (columns model, router and optionally tags)."""
    routers = df["router"] if "router" in df else pd.Series([None] * len(df))
    tags = df["tags"] if "tags" in df else pd.Series([None] * len(df))
    return [run_label(m, r if isinstance(r, str) and r else None, _tags_of(t))
            for m, r, t in zip(df["model"], routers, tags)]


def label_from_meta(meta: dict) -> str:
    """Label of a run from its ``meta.json`` (``tags`` missing in runs made before variant tags)."""
    return run_label(meta["model"], meta.get("router"), tuple(meta.get("tags") or ()))


def display_name(label: str) -> str:
    """Human-readable name, e.g. ``SAGE-TS (wavelet prior) + linear, param-matched``."""
    base, tags = split_tags(label)
    return BASE_NAMES.get(base, base) + "".join(TAG_NAMES[t] for t in tags)


def short_name(label: str) -> str:
    """Compact name for crowded axes, e.g. ``SAGE calibrated +lin pm``."""
    base, tags = split_tags(label)
    return BASE_SHORT.get(base, base) + "".join(TAG_SHORT[t] for t in tags)


def color_of(label: str) -> str:
    """Colour of the label's base model (tags are shown by hatching, see :func:`hatch_of`)."""
    return MODEL_COLORS.get(label) or MODEL_COLORS.get(split_tags(label)[0], INK_2)


def hatch_of(label: str) -> str:
    """Bar hatch for the variant tags: none, ``//`` for +linear, ``xx`` for +linear param-matched."""
    return HATCHES.get(split_tags(label)[1], "")


def order_labels(labels) -> list[str]:
    """Unique labels sorted by base model (:data:`BASE_ORDER`), then by tags; unknown bases last, A-Z."""
    def key(label: str):
        base, tags = split_tags(label)
        i = BASE_ORDER.index(base) if base in BASE_ORDER else len(BASE_ORDER)
        return (i, base if i == len(BASE_ORDER) else "", len(tags), tags)
    return sorted(set(labels), key=key)

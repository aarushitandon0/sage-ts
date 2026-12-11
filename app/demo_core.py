"""Logic behind the Streamlit demo, kept free of Streamlit so it can be tested.

The demo takes raw ETT-format values, scales them with the *training* scaler saved next to the
checkpoint, runs SAGE-TS (and optionally the baselines) on a lookback window, and reports the
forecast, per-patch burstiness, per-layer gates and burstiness-based anomaly flags.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd
import yaml

from sage.utils.analysis import forecast, sage_aux, step_burstiness
from sage.utils.checkpoint import load_run_model

REPO_ROOT = Path(__file__).resolve().parents[1]
ETT_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


class DemoInputError(ValueError):
    """The uploaded data cannot be used; the message is shown to the user as is."""


@dataclass
class Assets:
    """Everything the demo needs, loaded once."""

    sage: object
    meta: dict
    baselines: dict[str, object]
    columns: list[str]
    mean: np.ndarray
    scale: np.ndarray
    thresholds: dict[str, float]
    sample: pd.DataFrame
    baseline_notes: list[str] = field(default_factory=list)
    variants: dict[str, object] = field(default_factory=dict)   # label -> extra SAGE-TS model
    variant_meta: dict[str, dict] = field(default_factory=dict)

    @property
    def L(self) -> int:
        """Lookback length of the checkpoint."""
        return self.meta["L"]

    @property
    def H(self) -> int:
        """Horizon of the checkpoint."""
        return self.meta["H"]

    @property
    def sage_label(self) -> str:
        """Label of the routed model, e.g. ``sage_learned``."""
        return f"sage_{self.meta['router']}"


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_assets(config_path: str | Path = REPO_ROOT / "app" / "app_config.yaml") -> Assets:
    """Load the checkpoint(s), scaler, thresholds and sample data named in the app config (CPU only).

    Args:
        config_path: YAML with ``checkpoint``, ``baselines``, ``sample_csv``, ``scaler``, ``thresholds``
            and optional ``variants`` (extra SAGE-TS checkpoints with the same L/H).

    Returns:
        :class:`Assets`.

    Raises:
        FileNotFoundError: If a required asset is missing (run ``scripts/export_demo_assets.py``).
    """
    cfg = yaml.safe_load(Path(config_path).read_text())
    ckpt = _resolve(cfg["checkpoint"])
    if not (ckpt / "best.pt").exists():
        raise FileNotFoundError(f"{ckpt / 'best.pt'} not found; run scripts/export_demo_assets.py first")
    sage, meta = load_run_model(ckpt, "cpu")
    if meta["model"] != "sage_ts":
        raise ValueError(f"{ckpt} is a {meta['model']} run; the demo needs a sage_ts checkpoint")
    baselines, notes = {}, []
    for name, p in (cfg.get("baselines") or {}).items():
        p = _resolve(p)
        if (p / "best.pt").exists():
            model, bmeta = load_run_model(p, "cpu")
            if (bmeta["L"], bmeta["H"]) == (meta["L"], meta["H"]):
                baselines[name] = model
            else:
                notes.append(f"{name}: L/H differ from the sage_ts checkpoint, skipped")
    variants, variant_meta = {}, {}
    for name, p in (cfg.get("variants") or {}).items():
        p = _resolve(p)
        if (p / "best.pt").exists():
            model, vmeta = load_run_model(p, "cpu")
            if vmeta["model"] == "sage_ts" and (vmeta["L"], vmeta["H"]) == (meta["L"], meta["H"]):
                variants[name], variant_meta[name] = model, vmeta
            else:
                notes.append(f"{name}: not a sage_ts run with the same L/H, skipped")
    sc = json.loads(_resolve(cfg["scaler"]).read_text())
    return Assets(
        sage=sage, meta=meta, baselines=baselines, columns=sc["columns"], mean=np.array(sc["mean"]),
        scale=np.array(sc["scale"]), thresholds=json.loads(_resolve(cfg["thresholds"]).read_text()),
        sample=pd.read_csv(_resolve(cfg["sample_csv"])), baseline_notes=notes,
        variants=variants, variant_meta=variant_meta,
    )


def parse_csv(source: str | Path | IO, columns: list[str], L: int) -> pd.DataFrame:
    """Read and validate an ETT-format CSV (a ``date`` column is optional).

    Args:
        source: Path or file-like object.
        columns: Required numeric columns, in model order.
        L: Minimum number of rows (the lookback length).

    Returns:
        DataFrame with the ``columns`` (float) and, if present, ``date``.

    Raises:
        DemoInputError: With a user-readable message on any problem.
    """
    try:
        df = pd.read_csv(source)
    except Exception as e:  # unreadable / not a CSV
        raise DemoInputError(f"Could not read the file as CSV ({type(e).__name__}: {e}).") from e
    if df.empty:
        raise DemoInputError("The CSV has no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise DemoInputError(
            f"Missing column(s): {', '.join(missing)}. Expected header: date (optional), {', '.join(columns)}."
        )
    try:
        vals = df[columns].astype(float)
    except (ValueError, TypeError) as e:
        raise DemoInputError(f"Non-numeric values in the data columns ({e}).") from e
    if not np.isfinite(vals.to_numpy()).all():
        raise DemoInputError("The data columns contain empty or non-finite values (NaN/inf).")
    if len(df) < L:
        raise DemoInputError(f"The CSV has {len(df)} rows but the model needs a lookback of {L} rows.")
    out = vals.copy()
    if "date" in df.columns:
        out.insert(0, "date", df["date"].astype(str))
    return out.reset_index(drop=True)


def max_start(n_rows: int, L: int, H: int) -> tuple[int, bool]:
    """Largest valid window start, and whether ground truth (L+H rows) exists for the last window."""
    if n_rows >= L + H:
        return n_rows - (L + H), True
    return n_rows - L, False


@dataclass
class DemoResult:
    """Outputs for one window (arrays on the normalised scale)."""

    x: np.ndarray                     # (L, C) lookback
    truth: np.ndarray | None          # (H, C) or None
    forecasts: dict[str, np.ndarray]  # model label -> (H, C)
    burstiness: np.ndarray            # (C, N) per patch
    gates: np.ndarray                 # (layers, C, N)


def run_window(assets: Assets, raw: np.ndarray, start: int) -> DemoResult:
    """Scale ``raw`` (rows, C) with the training scaler and run the models on the window at ``start``.

    Only rows ``start .. start+L`` reach the models; the horizon rows are kept for scoring only.
    """
    L, H = assets.L, assets.H
    z = (raw - assets.mean) / assets.scale
    x = z[start : start + L]
    truth = z[start + L : start + L + H] if start + L + H <= len(z) else None
    y, aux = sage_aux(assets.sage, x[None])
    forecasts = {assets.sage_label: y[0]}
    for name, m in assets.baselines.items():
        forecasts[name] = forecast(m, x[None])[0]
    return DemoResult(x, truth, forecasts, aux["burstiness"][0], aux["gates"][:, 0])


def flag_steps(x_channel: np.ndarray, threshold: float) -> np.ndarray:
    """Boolean mask (L,) of steps whose burstiness score exceeds ``threshold``."""
    return step_burstiness(x_channel) > threshold


def to_raw(assets: Assets, z: np.ndarray, channel: int) -> np.ndarray:
    """Map normalised values of one channel back to raw units."""
    return z * assets.scale[channel] + assets.mean[channel]


def scores(res: DemoResult) -> pd.DataFrame:
    """MSE/MAE (normalised scale, all channels) of each forecast against the truth; empty if no truth."""
    if res.truth is None:
        return pd.DataFrame(columns=["model", "MSE", "MAE"])
    return pd.DataFrame([
        {"model": k, "MSE": float(np.mean((v - res.truth) ** 2)), "MAE": float(np.mean(np.abs(v - res.truth)))}
        for k, v in res.forecasts.items()
    ])

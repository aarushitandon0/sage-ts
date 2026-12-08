"""Tests for experiments/make_figures.py (figure smoke tests need data/raw/ETTh1.csv; models are untrained)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import make_figures as mf  # noqa: E402

from sage.data.ett import DATA_ROOT  # noqa: E402
from sage.utils.checkpoint import load_run_model  # noqa: E402
from tests.helpers import write_run  # noqa: E402

needs_data = pytest.mark.skipif(not (DATA_ROOT / "ETTh1.csv").exists(), reason="run scripts/download_data.py")


def test_pick_windows_respects_gap_and_order():
    scores = np.array([1, 9, 8, 2, 7, 1, 1, 6.0])
    assert mf.pick_windows(scores, 3, min_gap=3) == [1, 4, 7]  # 2 is too close to 1
    assert mf.pick_windows(scores, 2, min_gap=1) == [1, 2]


def test_names_cover_every_model_label():
    # every label that has a colour (all models and routers in the grids) must have a display name,
    # otherwise forecast_examples crashes and ablation_bar silently drops the model
    from sage.utils.plotting import MODEL_COLORS
    assert set(MODEL_COLORS) <= set(mf.NAMES)
    assert set(MODEL_COLORS) <= set(mf.ORDER)


def test_window_scores_length():
    s = mf.window_scores(np.random.randn(300), 96, 96)
    assert s.shape == (300 - 192 + 1,) and (s > 0).all()


@needs_data
def test_all_figures_written_at_300_dpi(tmp_path):
    for name, model, router in (("sage", "sage_ts", "learned"), ("mamba", "mamba_only", None),
                                ("tr", "transformer_only", None)):
        write_run(tmp_path / name, model, router)
    write_run(tmp_path / "sage_m", "sage_ts", "learned", dataset="ETTm1")
    csv = tmp_path / "results.csv"
    rows = [dict(run_id=f"{d}{l}{s}", dataset=d, model=m, router=r, L=96, H=96, seed=s, mse=0.4 + 0.01 * s + 0.02 * i, mae=0.5)
            for i, (m, r) in enumerate([("mamba_only", ""), ("transformer_only", ""), ("sage_ts", "learned")])
            for d in ("ETTh1", "ETTm1") for s in (0, 1) for l in [i]]
    pd.DataFrame(rows).to_csv(csv, index=False)

    mf.style()
    sage, meta = load_run_model(tmp_path / "sage", "cpu")
    m2, meta2 = load_run_model(tmp_path / "sage_m", "cpu")
    base = {mf.label_of(mt): (m, mt) for m, mt in (load_run_model(tmp_path / n, "cpu") for n in ("mamba", "tr"))}
    out = tmp_path / "figs"
    mf.fig_heatmap(sage, meta, "cpu", 6, None, out)
    mf.fig_routing({"ETTh1": (sage, meta), "ETTm1": (m2, meta2)}, "cpu", out)
    mf.fig_forecasts({**base, "sage_learned": (sage, meta)}, meta, "cpu", 6, out)
    mf.fig_ablation(csv, out)
    mf.fig_anomaly(sage, meta, "cpu", 6, 4, 99.0, out)
    for name in ("heatmap", "routing_fraction", "forecast_examples", "ablation_bar", "anomaly_demo"):
        img = Image.open(out / f"{name}.png")
        assert round(img.info["dpi"][0]) == 300 and img.width > 1500, name

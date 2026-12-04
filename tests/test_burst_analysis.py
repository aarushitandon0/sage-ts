"""Tests for experiments/burst_analysis.py."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from sage.data.ett import DATA_ROOT
from sage.models.factory import build_model
from sage.utils.config import DEFAULTS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import burst_analysis as ba  # noqa: E402

CFG = {**DEFAULTS["model"], "d_model": 16, "n_layers": 1, "d_ff": 32, "n_heads": 2}


def test_window_burstiness_spike_and_causality():
    torch.manual_seed(0)
    x = 0.05 * torch.randn(3, 96, 2)
    x[1, 60, 1] += 5.0
    b = ba.window_burstiness(x)
    assert b.shape == (3,) and b[1] > 3 * max(b[0], b[2])
    # the score of a window depends only on that window's own values (no cross-window leakage)
    x2 = x.clone()
    x2[2] += torch.randn(96, 2)
    torch.testing.assert_close(ba.window_burstiness(x2)[:2], b[:2])


def test_gate_diagnostics_signs():
    rng = np.random.default_rng(0)
    b = rng.exponential(2.0, size=(50, 11))
    g_good = 1 / (1 + np.exp(-(np.log1p(b) - 1)))
    aux = {"burstiness": b, "gates": np.stack([g_good, 1 - g_good])}
    rows = ba.gate_diagnostics(aux)
    assert rows[0]["gate_burst_corr"] > 0.9 and rows[1]["gate_burst_corr"] < -0.9
    assert 0 <= rows[0]["transformer_share"] <= 1


def _save_run(root: Path, model_name: str, router, label: str) -> None:
    d = root / "ckpt" / f"ETTh1_{label}_L96_H96_s0"
    d.mkdir(parents=True)
    torch.manual_seed(0)
    m = build_model(model_name, 96, 96, CFG, router=router, sage_cfg=DEFAULTS["sage"])
    torch.save({"model": m.state_dict()}, d / "best.pt")
    (d / "meta.json").write_text(json.dumps({
        "dataset": "ETTh1", "model": model_name, "router": router, "L": 96, "H": 96, "seed": 0,
        "model_cfg": CFG, "sage_cfg": DEFAULTS["sage"], "max_rows": 2000}))


@pytest.mark.skipif(not (DATA_ROOT / "ETTh1.csv").exists(), reason="ETTh1.csv missing")
def test_analyse_end_to_end(tmp_path):
    _save_run(tmp_path, "dlinear", None, "dlinear")
    _save_run(tmp_path, "sage_ts", "wavelet_only", "sage_wavelet_only")
    ev, dg = ba.analyse(tmp_path, 90.0, torch.device("cpu"))
    assert set(ev["label"]) == {"dlinear", "sage_wavelet_only"}
    r = ev.iloc[0]
    assert 0 < r.n_bursty < r.n_test
    # all-window MSE is the window-weighted mix of bursty and calm MSE
    mix = (r.mse_bursty * r.n_bursty + r.mse_calm * (r.n_test - r.n_bursty)) / r.n_test
    assert mix == pytest.approx(r.mse_all, rel=1e-5)
    assert len(dg) == 1 and dg["gate_burst_corr"].iloc[0] > 0.5  # wavelet-only gate is monotone in b
    md = ba.to_markdown(ev, dg, 90.0)
    assert "Router diagnostics" in md and "sage_wavelet_only" in md
    assert ba.plot(ev, tmp_path / "p.png").exists()

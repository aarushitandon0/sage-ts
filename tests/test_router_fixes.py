"""Tests for the calibrated wavelet router and the wavelet-prior learned router (sage/models/sage_ts.py)."""

import json
import math

import pytest
import torch

from sage.models.factory import build_model, calibrate_model, run_label
from sage.models.sage_ts import CALIBRATED_ROUTERS, SAGETS
from sage.utils.checkpoint import load_run_model
from sage.utils.config import DEFAULTS
from tests.helpers import sine_batch

SMALL = dict(d_model=32, n_layers=2, n_heads=4, d_ff=64)


class _Windows(torch.utils.data.Dataset):
    """Minimal dataset of (x, y) windows: noisy sines with occasional spikes."""

    def __init__(self, n: int = 300, L: int = 96, C: int = 3, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        t = torch.arange(L, dtype=torch.float32)
        self.x = torch.sin(2 * math.pi * t[None, :, None] / 24 + torch.rand(n, 1, C, generator=g) * 6)
        self.x = self.x + 0.1 * torch.randn(n, L, C, generator=g)
        spikes = torch.rand(n, L, C, generator=g) < 0.01
        self.x = self.x + 5.0 * spikes

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        return self.x[i], torch.zeros(24, self.x.shape[2])


@pytest.mark.parametrize("router", CALIBRATED_ROUTERS)
def test_calibration_sets_median_and_balances_split(router):
    ds = _Windows()
    m = SAGETS(96, 24, router_type=router, **SMALL).eval()
    c = m.calibrate_router(ds)
    assert c is not None and m.gate_c.item() == pytest.approx(c)
    _, aux = m(ds.x[:200], return_aux=True)
    share = (aux["gates"][0] > 0.5).float().mean().item()
    assert 0.35 < share < 0.65  # median centre -> roughly half the patches go to the Transformer
    assert torch.corrcoef(torch.stack([torch.log1p(aux["burstiness"]).flatten(), aux["gates"][0].flatten()]))[0, 1] > 0.9


def test_calibration_is_noop_for_other_routers_and_models():
    ds = _Windows(n=20)
    for router in ("learned", "wavelet_only", "length_based", "random"):
        m = SAGETS(96, 24, router_type=router, **SMALL)
        assert m.calibrate_router(ds) is None
    assert calibrate_model(build_model("dlinear", 96, 24, SMALL), ds) is None
    w = SAGETS(96, 24, router_type="wavelet_only", **SMALL)
    assert w.gate_c.item() == pytest.approx(math.log1p(3.0))


def test_calibration_consumes_no_rng():
    ds = _Windows(n=50)
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    SAGETS(96, 24, router_type="wavelet_calibrated", **SMALL)  # construction draws RNG: re-seed after it
    m = SAGETS(96, 24, router_type="wavelet_calibrated", **SMALL)
    torch.manual_seed(123)
    m.calibrate_router(ds)
    torch.testing.assert_close(torch.rand(3), expected)


def test_prior_router_starts_exactly_at_calibrated_rule():
    ds = _Windows(n=64)
    torch.manual_seed(0)
    prior = SAGETS(96, 24, router_type="wavelet_prior", **SMALL).eval()
    cal = SAGETS(96, 24, router_type="wavelet_calibrated", **SMALL).eval()
    prior.calibrate_router(ds)
    cal.calibrate_router(ds)
    _, a1 = prior(ds.x[:8], return_aux=True)
    _, a2 = cal(ds.x[:8], return_aux=True)
    for g1, g2 in zip(a1["gates"], a2["gates"]):
        torch.testing.assert_close(g1, g2)


def test_prior_router_correction_gets_gradient_and_can_move():
    torch.manual_seed(0)
    m = SAGETS(96, 24, router_type="wavelet_prior", **SMALL)
    x, y = sine_batch(B=4, L=96, H=24, C=2)
    m.set_epoch(5)
    m.training_loss(x, y).backward()
    for layer in m.layers:
        last = layer.router[-1]
        assert last.weight.grad is not None and last.weight.grad.abs().sum() > 0
    assert m.gate_a.grad.abs() > 0 and m.gate_c.grad.abs() > 0


def test_labels_and_checkpoint_roundtrip_keeps_c(tmp_path):
    assert run_label("sage_ts", "wavelet_prior") == "sage_wavelet_prior"
    m = build_model("sage_ts", 96, 24, SMALL, router="wavelet_calibrated", sage_cfg=DEFAULTS["sage"])
    m.gate_c.data.fill_(2.345)
    torch.save({"model": m.state_dict()}, tmp_path / "best.pt")
    (tmp_path / "meta.json").write_text(json.dumps({
        "dataset": "ETTh1", "model": "sage_ts", "router": "wavelet_calibrated", "L": 96, "H": 24, "seed": 0,
        "model_cfg": {**DEFAULTS["model"], **SMALL}, "sage_cfg": DEFAULTS["sage"], "max_rows": None}))
    loaded, meta = load_run_model(tmp_path)
    assert loaded.gate_c.item() == pytest.approx(2.345)  # c travels with the weights, no recalibration needed

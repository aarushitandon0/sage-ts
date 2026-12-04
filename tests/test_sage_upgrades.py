"""Tests for the approved SAGE-TS upgrades: linear skip path, load-balancing router, parameter matching."""

import pytest
import torch

from sage.models.baselines import PatchForecaster
from sage.models.dlinear import DLinear
from sage.models.factory import build_model, param_matched_cfg, run_label
from sage.models.layers import count_parameters
from sage.models.sage_ts import ROUTER_TYPES, SAGETS, switch_balance_loss
from sage.utils.checkpoint import split_label, split_tags
from tests.helpers import overfit, sine_batch

SMALL = dict(d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0)
CFG64 = {"patch_len": 16, "stride": 8, "d_model": 64, "n_layers": 2, "d_ff": 128, "n_heads": 4, "dropout": 0.1}


# ------------------------------------------------------------------ linear skip path
@pytest.mark.parametrize("make", [
    lambda lin: SAGETS(96, 24, router_type="wavelet_calibrated", linear_skip=lin, **SMALL),
    lambda lin: PatchForecaster("transformer", 96, 24, linear_skip=lin, **SMALL),
])
def test_linear_skip_off_keeps_old_state_dict(make):
    # old checkpoints (no linear path) must still load: no new keys unless the flag is on
    off, on = make(False), make(True)
    assert not any(k.startswith("linear.") for k in off.state_dict())
    extra = set(on.state_dict()) - set(off.state_dict())
    assert extra and all(k.startswith("linear.") for k in extra)
    x, _ = sine_batch(B=4, L=96, H=24, C=3)
    assert on(x).shape == (4, 24, 3)


@pytest.mark.parametrize("make", [
    lambda: SAGETS(96, 24, router_type="wavelet_calibrated", linear_skip=True, **SMALL),
    lambda: PatchForecaster("transformer", 96, 24, linear_skip=True, **SMALL),
])
def test_linear_skip_is_dlinear_on_revin_normalised_input(make):
    # with the deep head zeroed, the forecast is exactly RevIN-denorm(DLinear(RevIN-norm(x)))
    m = make().eval()
    for p in m.head.parameters():
        torch.nn.init.zeros_(p)
    x, _ = sine_batch(B=4, L=96, H=24, C=3)
    mu, sd = x.mean(1, keepdim=True), torch.sqrt(x.var(1, unbiased=False, keepdim=True) + m.revin.eps)
    ref = DLinear(96, 24)
    ref.load_state_dict(m.linear.state_dict())
    expected = ref((x - mu) / sd) * sd + mu
    with torch.no_grad():
        assert torch.allclose(m(x), expected, atol=1e-5)


def test_linear_skip_model_learns():
    x, y = sine_batch(B=16, L=96, H=24, C=2)
    m = SAGETS(96, 24, router_type="wavelet_calibrated", linear_skip=True, **SMALL)
    assert overfit(m, x, y, steps=150) < 0.05


# ------------------------------------------------------------------ load-balancing router
def test_switch_balance_loss_values():
    assert switch_balance_loss(torch.full((8, 10), 0.5)).item() == pytest.approx(1.0)  # f = 0, P = 0.5
    half = torch.cat([torch.full((8, 5), 0.9), torch.full((8, 5), 0.1)], 1)
    assert switch_balance_loss(half).item() == pytest.approx(1.0)  # balanced: f = P = 0.5
    collapsed = switch_balance_loss(torch.full((8, 10), 0.9)).item()  # all to the Transformer
    assert collapsed == pytest.approx(1.8) and collapsed > 1.0


def test_learned_balanced_router_uses_balance_not_entropy():
    assert "learned_balanced" in ROUTER_TYPES
    m = SAGETS(96, 24, router_type="learned_balanced", ent_weight=0.5, bal_weight=0.1, **SMALL)
    pred, y = torch.zeros(2, 24, 3), torch.ones(2, 24, 3)
    g = torch.full((6, m.n_patches), 0.9)  # entropy > 0 but must not count
    m.set_epoch(5)
    assert m.loss_from(pred, y, [g, g]).item() == pytest.approx(1.0 + 0.1 * 1.8, abs=1e-6)
    learned = SAGETS(96, 24, router_type="learned", ent_weight=0.5, **SMALL)
    learned.set_epoch(5)
    assert learned.loss_from(pred, y, [g, g]).item() > 1.0 + 0.1  # the entropy term is unchanged there


def test_learned_balanced_gate_has_router_and_gradients():
    m = SAGETS(96, 24, router_type="learned_balanced", **SMALL)
    x, y = sine_batch(B=4, L=96, H=24, C=2)
    m.training_loss(x, y).backward()
    assert all(l.router[0].weight.grad is not None and l.router[0].weight.grad.abs().sum() > 0 for l in m.layers)
    _, aux = m(x, return_aux=True)
    assert all(((g > 0) & (g < 1)).all() for g in aux["gates"])


# ------------------------------------------------------------------ labels, tags, parameter matching
def test_labels_with_tags_roundtrip():
    assert run_label("sage_ts", "wavelet_calibrated", ("lin", "pm")) == "sage_wavelet_calibrated_lin_pm"
    assert run_label("transformer_only", None, ("lin",)) == "transformer_only_lin"
    assert run_label("sage_ts", "learned") == "sage_learned"
    for label, base, tags in [("sage_wavelet_calibrated_lin_pm", "sage_wavelet_calibrated", ("lin", "pm")),
                              ("transformer_only_lin", "transformer_only", ("lin",)),
                              ("sage_learned_balanced", "sage_learned_balanced", ())]:
        assert split_tags(label) == (base, tags)
    assert split_label("sage_wavelet_prior_lin_pm") == ("sage_ts", "wavelet_prior")
    assert split_label("transformer_only_lin") == ("transformer_only", None)


@pytest.mark.parametrize("router", ["wavelet_calibrated", "learned_balanced"])
@pytest.mark.parametrize("lin", [False, True])
def test_param_matched_cfg_is_largest_fit(router, lin):
    target = max(count_parameters(build_model(m, 96, 96, CFG64, linear_skip=lin))
                 for m in ("mamba_only", "transformer_only"))
    cfg = param_matched_cfg(96, 96, CFG64, router, linear_skip=lin)
    assert cfg["d_model"] % cfg["n_heads"] == 0 and cfg["d_model"] < CFG64["d_model"]
    assert cfg["d_ff"] == 2 * cfg["d_model"]  # same width ratio as the base config
    n = count_parameters(SAGETS(96, 96, router_type=router, linear_skip=lin, **cfg))
    assert n <= target
    bigger = dict(cfg, d_model=cfg["d_model"] + cfg["n_heads"], d_ff=2 * (cfg["d_model"] + cfg["n_heads"]))
    assert count_parameters(SAGETS(96, 96, router_type=router, linear_skip=lin, **bigger)) > target


def test_build_model_with_tags():
    m = build_model("sage_ts", 96, 96, CFG64, router="wavelet_prior", tags=("lin", "pm"))
    assert m.linear is not None and m.embed.proj.out_features < 64
    t = build_model("transformer_only", 96, 96, CFG64, tags=("lin",))
    assert t.linear is not None
    with pytest.raises(ValueError):
        build_model("sage_ts", 96, 96, CFG64, router="learned", tags=("bogus",))
    with pytest.raises(ValueError):
        build_model("transformer_only", 96, 96, CFG64, tags=("pm",))  # pm only applies to SAGE-TS

"""Tests for sage.models.sage_ts."""

import math

import pytest
import torch

from sage.data.synthetic import SyntheticDataset
from sage.models.factory import build_model, run_label
from sage.models.layers import count_parameters, fold_channels
from sage.models.revin import RevIN
from sage.models.sage_ts import ROUTER_TYPES, SAGETS, binary_entropy
from sage.models.wavelet import burstiness_per_patch
from tests.helpers import overfit, sine_batch

SMALL = dict(d_model=32, n_layers=2, n_heads=4, d_ff=64)


@pytest.mark.parametrize("router", ROUTER_TYPES)
@pytest.mark.parametrize("use_exchange", [True, False])
def test_output_shape(router, use_exchange):
    m = SAGETS(96, 96, router_type=router, use_exchange=use_exchange)
    x = torch.randn(4, 96, 7)
    y, aux = m(x, return_aux=True)
    assert y.shape == (4, 96, 7)
    assert aux["burstiness"].shape == (28, 11)
    assert len(aux["gates"]) == 2 and all(g.shape == (28, 11) for g in aux["gates"])
    if use_exchange:
        assert len(aux["alpha"]) == 2 and len(aux["beta"]) == 2
    else:
        assert aux["alpha"] is None and aux["beta"] is None


def test_burstiness_never_sees_horizon():
    L, H = 96, 96
    ds = SyntheticDataset("B", "test", L, H, seed=0, window_stride=97)
    i = 3
    k, st = ds.index[i]
    x1, y1, _ = ds[i]
    ds.series[k].values[st + L : st + L + H] += 7.0 * torch.randn(H).numpy()  # rewrite the horizon
    x2, y2, _ = ds[i]
    assert torch.equal(x1, x2) and not torch.equal(y1, y2)
    m = SAGETS(L, H, router_type="wavelet_only", **SMALL).eval()
    out1, aux1 = m(x1[None], return_aux=True)
    out2, aux2 = m(x2[None], return_aux=True)
    torch.testing.assert_close(aux1["burstiness"], aux2["burstiness"], rtol=0, atol=0)
    torch.testing.assert_close(out1, out2, rtol=0, atol=0)
    # and it is exactly the score of the RevIN-normalised lookback
    ref = burstiness_per_patch(fold_channels(RevIN(1)(x1[None], "norm")), 16, 8)
    torch.testing.assert_close(aux1["burstiness"], ref)


@pytest.mark.parametrize("router", ["learned", "wavelet_only"])
def test_gradients_reach_experts_router_alpha_beta(router):
    torch.manual_seed(0)
    m = SAGETS(96, 24, router_type=router, **SMALL)
    x, y = sine_batch(B=4, L=96, H=24, C=2)
    m.set_epoch(5)
    m.training_loss(x, y).backward()

    def has_grad(module):
        return any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())

    for layer in m.layers:
        assert has_grad(layer.mamba), "mamba expert"
        assert has_grad(layer.attn), "transformer expert"
        assert layer.alpha.grad is not None and layer.alpha.grad.abs() > 0
        assert layer.beta.grad is not None and layer.beta.grad.abs() > 0
        if router == "learned":
            assert has_grad(layer.router), "router MLP"
    if router == "wavelet_only":
        assert m.gate_a.grad.abs() > 0 and m.gate_c.grad.abs() > 0


def test_exchange_gets_gradient_once_alpha_nonzero():
    torch.manual_seed(0)
    m = SAGETS(96, 24, router_type="learned", **SMALL)
    with torch.no_grad():
        for layer in m.layers:
            layer.alpha.fill_(0.5)
            layer.beta.fill_(0.5)
    x, y = sine_batch(B=4, L=96, H=24, C=2)
    m.training_loss(x, y).backward()
    assert m.layers[0].xattn_m.in_proj_weight.grad.abs().sum() > 0
    assert m.layers[0].xattn_t.in_proj_weight.grad.abs().sum() > 0


def test_overfit_single_batch():
    torch.manual_seed(0)
    x, y = sine_batch(B=32, C=1)  # C=1 keeps B'=32 so the CPU mamba scan stays fast
    m = SAGETS(96, 96, router_type="learned", dropout=0.0)
    final = overfit(m, x, y, steps=300)
    assert final < 0.05, final


def test_length_based_gate_exact():
    m = SAGETS(96, 96, router_type="length_based", **SMALL)
    N = m.n_patches
    n1 = math.ceil(N / 3)
    expected = torch.tensor([0.0] * (N - n1) + [1.0] * n1)
    _, aux = m(torch.randn(3, 96, 2), return_aux=True)
    for g in aux["gates"]:
        assert torch.equal(g, expected.expand(6, N))
    assert expected.tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]  # N = 11 for L = 96


@pytest.mark.parametrize("router", ["learned", "wavelet_only"])
def test_soft_gates_in_open_interval(router):
    torch.manual_seed(0)
    m = SAGETS(96, 96, router_type=router, **SMALL)
    x = torch.randn(4, 96, 3)
    x[0, 50, 0] += 20.0  # include a spike
    _, aux = m(x, return_aux=True)
    for g in aux["gates"]:
        assert not torch.isnan(g).any()
        assert (g > 0).all() and (g < 1).all()


def test_wavelet_gate_higher_on_spike():
    m = SAGETS(96, 96, router_type="wavelet_only", **SMALL)
    t = torch.arange(96.0)
    x = torch.sin(2 * math.pi * t / 24).repeat(1, 1).T[None]  # (1, 96, 1)
    x[0, 60, 0] += 5.0
    _, aux = m(x, return_aux=True)
    g = aux["gates"][0][0]
    spike_patch = 60 // 8  # patch 7 covers 56..71
    assert g[spike_patch] > 0.9 and g[:5].max() < 0.5


def test_random_gate_binary_and_fixed_at_eval():
    torch.manual_seed(0)
    m = SAGETS(96, 96, router_type="random", **SMALL)
    x = torch.randn(4, 96, 2)
    m.eval()
    _, a1 = m(x, return_aux=True)
    _, a2 = m(x, return_aux=True)
    for g1, g2 in zip(a1["gates"], a2["gates"]):
        assert torch.equal(g1, g2)
        assert set(g1.unique().tolist()) <= {0.0, 1.0}
        assert 0.2 < g1.mean() < 0.8
    m.train()
    _, a3 = m(x, return_aux=True)
    _, a4 = m(x, return_aux=True)
    assert not torch.equal(a3["gates"][0], a4["gates"][0])


def test_entropy_warmup():
    m = SAGETS(96, 24, router_type="learned", ent_weight=1.0, ent_warmup_epochs=2, **SMALL).eval()
    x, y = sine_batch(B=2, L=96, H=24, C=1)
    pred, aux = m(x, return_aux=True)
    mse = torch.nn.functional.mse_loss(pred, y)
    ent = torch.stack([binary_entropy(g).mean() for g in aux["gates"]]).mean()
    for epoch, factor in [(0, 0.0), (1, 0.5), (2, 1.0), (7, 1.0)]:
        m.set_epoch(epoch)
        torch.testing.assert_close(m.loss_from(pred, y, aux["gates"]), mse + factor * ent)
    assert binary_entropy(torch.tensor([0.5])).item() == pytest.approx(math.log(2))


def test_param_counts_within_25_percent():
    counts = {}
    for router in ROUTER_TYPES:
        counts[f"sage_{router}"] = count_parameters(SAGETS(96, 96, router_type=router))
    for name, n in counts.items():
        print(f"{name}: {n:,}")
    # reported, not asserted: the exchange ablation drops two cross-attention blocks (~29% fewer)
    print(f"sage_learned_no_exchange: {count_parameters(SAGETS(96, 96, router_type='learned', use_exchange=False)):,}")
    lo, hi = min(counts.values()), max(counts.values())
    assert hi <= 1.25 * lo, counts


def test_factory_builds_sage():
    m = build_model("sage_ts", 96, 48, SMALL, router="wavelet_only", sage_cfg={"use_exchange": False})
    assert isinstance(m, SAGETS) and not m.use_exchange
    assert run_label("sage_ts", "learned") == "sage_learned"
    with pytest.raises(ValueError):
        build_model("sage_ts", 96, 48, SMALL, router=None)

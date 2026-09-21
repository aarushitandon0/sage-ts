"""Tests for sage.models.experts, sage.models.layers, sage.models.baselines, sage.models.factory."""

import pytest
import torch

from sage.models.baselines import PatchForecaster
from sage.models.experts import MambaExpert, TransformerExpert
from sage.models.factory import build_model, canonical_name
from sage.models.layers import FeedForward, FlattenHead, PatchEmbedding, count_parameters, fold_channels, unfold_channels
from tests.helpers import overfit, sine_batch


@pytest.mark.parametrize("expert_cls", [MambaExpert, TransformerExpert])
def test_expert_shapes(expert_cls):
    e = expert_cls(64)
    x = torch.randn(5, 11, 64)
    assert e(x).shape == (5, 11, 64)


def test_mamba_expert_is_causal():
    torch.manual_seed(0)
    e = MambaExpert(32).eval()
    x = torch.randn(2, 12, 32)
    x2 = x.clone()
    x2[:, 7:] += 1.0
    torch.testing.assert_close(e(x)[:, :7], e(x2)[:, :7])


def test_layers_shapes_and_fold():
    x = torch.randn(4, 96, 7)
    z = fold_channels(x)
    assert z.shape == (28, 96)
    torch.testing.assert_close(z[1 * 7 + 3], x[1, :, 3])
    torch.testing.assert_close(unfold_channels(z, 4, 7), x)
    emb = PatchEmbedding(96, 16, 8, 32)
    h = emb(z)
    assert h.shape == (28, 11, 32)
    assert FeedForward(32, 64)(h).shape == h.shape
    assert FlattenHead(11, 32, 48)(h).shape == (28, 48)


@pytest.mark.parametrize("expert", ["mamba", "transformer"])
def test_baseline_shapes(expert):
    m = PatchForecaster(expert, L=96, H=96)
    x = torch.randn(4, 96, 7)
    assert m(x).shape == (4, 96, 7)
    print(f"{expert}_only params: {count_parameters(m):,}")


@pytest.mark.parametrize("expert", ["mamba", "transformer"])
def test_baseline_overfits_single_batch(expert):
    torch.manual_seed(0)
    x, y = sine_batch(B=32, C=1)  # C=1 keeps B'=32 so the CPU mamba scan stays fast
    m = PatchForecaster(expert, L=96, H=96, dropout=0.0)
    final = overfit(m, x, y, steps=300)
    assert final < 0.05, final


def test_factory():
    assert canonical_name("mamba") == "mamba_only"
    m = build_model("transformer", 96, 48, {"d_model": 32, "n_layers": 1})
    assert m(torch.randn(2, 96, 3)).shape == (2, 48, 3)
    with pytest.raises(ValueError):
        canonical_name("lstm")

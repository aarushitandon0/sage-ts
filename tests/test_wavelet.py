"""Tests for sage.models.wavelet."""

import math

import numpy as np
import torch

from sage.models.patching import num_patches
from sage.models.wavelet import (
    HaarDetail,
    burstiness_per_patch,
    burstiness_per_step,
    haar_details,
)


def _inorm(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-5)


def test_shapes():
    x = torch.randn(5, 96)
    assert haar_details(x).shape == (5, 3, 96)
    assert burstiness_per_step(x).shape == (5, 96)
    assert burstiness_per_patch(x, 16, 8).shape == (5, num_patches(96, 16, 8))
    assert burstiness_per_patch(torch.randn(2, 512), 16, 8).shape == (2, 63)


def test_filters_are_fixed_buffers():
    m = HaarDetail(3)
    assert "filters" in dict(m.named_buffers())
    assert len(list(m.parameters())) == 0
    assert not m.filters.requires_grad


def test_detail_matches_definition():
    rng = np.random.default_rng(0)
    x = rng.normal(size=64)
    d = haar_details(torch.tensor(x, dtype=torch.float32)[None]).numpy()[0]
    xp = np.concatenate([np.full(7, x[0]), x])  # replicate left pad
    for j in (1, 2, 3):
        w = 2 ** (j - 1)
        for t in (0, 3, 20, 63):
            tp = t + 7
            ref = (xp[tp - w + 1 : tp + 1].mean() - xp[tp - 2 * w + 1 : tp - w + 1].mean()) / math.sqrt(2)
            assert abs(d[j - 1, t] - ref) < 1e-5


def test_single_spike_dominates():
    x = torch.zeros(1, 512)
    x[0, 200] = 1.0
    s = burstiness_per_patch(_inorm(x), 16, 8)[0]
    starts = torch.arange(len(s)) * 8
    contains = (starts <= 200) & (200 < starts + 16)
    spike_score = s[contains].max()
    others = s[~contains].median()
    assert spike_score > 0
    assert spike_score >= 10 * others


def test_spike_on_noisy_sinusoid_dominates():
    torch.manual_seed(0)
    t = torch.arange(512.0)
    x = torch.sin(2 * math.pi * t / 64) + 0.02 * torch.randn(512)
    x[200] += 5.0
    s = burstiness_per_patch(_inorm(x)[None], 16, 8)[0]
    starts = torch.arange(len(s)) * 8
    contains = (starts <= 200) & (200 < starts + 16)
    assert s[contains].max() >= 10 * s[~contains].median()


def test_smooth_sinusoid_is_calm():
    t = torch.arange(512.0)
    for period in (32, 64, 200):
        x = _inorm(torch.sin(2 * math.pi * t / period))[None]
        assert burstiness_per_patch(x, 16, 8).max() <= 3.0, period


def test_detail_coefficients_causal():
    torch.manual_seed(0)
    x = torch.randn(3, 128)
    t0 = 70
    x2 = x.clone()
    x2[:, t0:] = torch.randn(3, 128 - t0) * 10
    d1, d2 = haar_details(x), haar_details(x2)
    torch.testing.assert_close(d1[..., :t0], d2[..., :t0], rtol=0, atol=0)
    assert not torch.allclose(d1[..., t0:], d2[..., t0:])


def test_floor_prevents_nan_on_constant():
    x = torch.zeros(2, 96)  # an instance-normalised constant series is all zeros
    for fn in (burstiness_per_step, burstiness_per_patch):
        s = fn(x)
        assert torch.isfinite(s).all()
        assert (s == 0).all()


def test_no_grad():
    x = torch.randn(2, 96, requires_grad=True)
    assert not burstiness_per_patch(x).requires_grad

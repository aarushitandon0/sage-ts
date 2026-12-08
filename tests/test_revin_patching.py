"""Tests for sage.models.revin and sage.models.patching."""

import pytest
import torch

from sage.models.patching import make_patches, num_patches
from sage.models.revin import RevIN


@pytest.mark.parametrize("affine", [False, True])
def test_revin_roundtrip(affine):
    torch.manual_seed(0)
    x = torch.randn(4, 96, 7) * 5 + 3
    rev = RevIN(7, affine=affine)
    z = rev(x, "norm")
    assert z.shape == x.shape
    if not affine:
        torch.testing.assert_close(z.mean(1), torch.zeros(4, 7), atol=1e-5, rtol=0)
        torch.testing.assert_close(z.std(1, unbiased=False), torch.ones(4, 7), atol=1e-3, rtol=0)
    torch.testing.assert_close(rev(z, "denorm"), x, atol=1e-4, rtol=1e-4)


def test_revin_denorm_uses_input_stats():
    x = torch.randn(2, 50, 3) * 2 + 10
    rev = RevIN(3)
    rev(x, "norm")
    y = torch.zeros(2, 20, 3)  # a "zero" forecast maps back to the lookback mean
    torch.testing.assert_close(rev(y, "denorm"), x.mean(1, keepdim=True).expand(2, 20, 3))


def test_revin_bad_mode():
    with pytest.raises(ValueError):
        RevIN(2)(torch.zeros(1, 4, 2), "oops")


def test_make_patches_shape_and_content():
    x = torch.arange(96.0).repeat(3, 1)
    p = make_patches(x, 16, 8)
    assert p.shape == (3, num_patches(96, 16, 8), 16) == (3, 11, 16)
    torch.testing.assert_close(p[0, 2], torch.arange(16.0, 32.0))
    assert make_patches(torch.zeros(2, 512)).shape == (2, 63, 16)


def test_make_patches_too_short():
    with pytest.raises(ValueError):
        make_patches(torch.zeros(1, 10), 16, 8)

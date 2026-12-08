"""Tests for sage.models.dlinear and its factory registration."""

import pytest
import torch

from sage.models.dlinear import DLinear, MovingAverage
from sage.models.factory import build_model, run_label
from tests.helpers import overfit, sine_batch


def test_moving_average_constant_and_length():
    x = torch.full((2, 50, 3), 4.0)
    out = MovingAverage(25)(x)
    assert out.shape == x.shape
    torch.testing.assert_close(out, x)
    with pytest.raises(ValueError):
        MovingAverage(4)


def test_dlinear_shapes_and_factory():
    m = build_model("dlinear", 96, 48, {"d_model": 64})
    assert isinstance(m, DLinear) and run_label("dlinear") == "dlinear"
    assert m(torch.randn(4, 96, 7)).shape == (4, 48, 7)


def test_dlinear_init_predicts_lookback_mean():
    x = torch.randn(3, 96, 2)
    y = DLinear(96, 10)(x)
    torch.testing.assert_close(y, x.mean(1, keepdim=True).expand(-1, 10, -1), atol=1e-5, rtol=1e-5)


def test_dlinear_learns():
    torch.manual_seed(0)
    x, y = sine_batch(B=32, L=96, H=24, C=3)
    m = DLinear(96, 24)
    before = torch.nn.functional.mse_loss(m(x), y).item()
    assert overfit(m, x, y, steps=300, lr=1e-2) < 0.5 * before

"""Tests for sage.utils.metrics."""

import math

import torch

from sage.utils.metrics import mae, masked_mse, mse


def test_mse_mae():
    p = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    y = torch.zeros(2, 2)
    assert mse(p, y) == 7.5
    assert mae(p, y) == 2.5


def test_masked_mse_splits():
    p = torch.tensor([[2.0, 0.0, 1.0, 0.0]])
    y = torch.zeros(1, 4)
    m = torch.tensor([[True, False, False, False]])
    out = masked_mse(p, y, m)
    assert out["spike"] == 4.0
    assert math.isclose(out["calm"], 1.0 / 3)


def test_masked_mse_channels_and_calm_override():
    p = torch.ones(2, 3, 4)
    y = torch.zeros(2, 3, 4)
    m = torch.zeros(2, 3, dtype=torch.bool)
    out = masked_mse(p, y, m, calm_mask=torch.zeros(2, 3, dtype=torch.bool))
    assert math.isnan(out["spike"]) and math.isnan(out["calm"])
    m[0, 0] = True
    assert masked_mse(p, y, m)["spike"] == 1.0

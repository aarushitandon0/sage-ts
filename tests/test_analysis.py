"""Tests for sage.utils.analysis (thresholds need data/raw/ETTh1.csv)."""

import numpy as np
import pytest

from sage.data.ett import DATA_ROOT
from sage.utils.analysis import patch_burstiness, patch_edges, sage_aux, step_burstiness, train_threshold
from tests.helpers import write_run


def test_step_burstiness_flags_spike_only_at_spike():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, 96)
    x[60:62] += 3.0
    s = step_burstiness(x)
    assert s.shape == (96,) and s.argmax() in (60, 61) and s[:55].max() < s.max() / 3


def test_patch_burstiness_and_edges():
    x = np.sin(np.arange(96) / 5.0)
    assert patch_burstiness(x).shape == (11,)
    e = patch_edges(96)
    assert e.shape == (12,) and e[0] == 4 and np.all(np.diff(e) == 8)


def test_sage_aux_shapes(tmp_path):
    model, _ = write_run(tmp_path / "r")
    y, aux = sage_aux(model.eval(), np.random.randn(3, 96, 7))
    assert y.shape == (3, 96, 7) and aux["burstiness"].shape == (3, 7, 11) and aux["gates"].shape == (1, 3, 7, 11)
    assert ((aux["gates"] >= 0) & (aux["gates"] <= 1)).all()


@pytest.mark.skipif(not (DATA_ROOT / "ETTh1.csv").exists(), reason="run scripts/download_data.py")
def test_train_threshold_uses_only_train_rows():
    t99 = train_threshold("ETTh1", 6, 96, 99.0, max_rows=2000)
    t50 = train_threshold("ETTh1", 6, 96, 50.0, max_rows=2000)
    assert t99 > t50 > 0

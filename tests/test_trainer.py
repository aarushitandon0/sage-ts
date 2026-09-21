"""Tests for sage.utils.trainer, sage.utils.config and sage.utils.seed."""

import math

import torch
from torch.utils.data import DataLoader, TensorDataset

from sage.models.baselines import PatchForecaster
from sage.utils.config import load_config
from sage.utils.seed import resolve_device, set_seed
from sage.utils.trainer import Trainer, peak_memory_mb
from tests.helpers import sine_batch


def _loaders():
    x, y = sine_batch(B=64, L=32, H=16, C=2)
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=16, shuffle=True), DataLoader(ds, batch_size=16)


def _model():
    return PatchForecaster("transformer", L=32, H=16, d_model=16, n_layers=1, d_ff=32, n_heads=2)


def test_fit_checkpoints_and_resume(tmp_path):
    set_seed(0)
    tr_dl, va_dl = _loaders()
    t = Trainer(_model(), torch.device("cpu"), tmp_path, max_epochs=2, log=lambda s: None)
    hist = t.fit(tr_dl, va_dl)
    assert len(hist) == 2
    assert (tmp_path / "best.pt").exists() and (tmp_path / "last.pt").exists()
    assert all(h["sec_per_epoch"] > 0 for h in hist)
    assert all(math.isfinite(h["peak_mem_mb"]) and h["peak_mem_mb"] > 0 for h in hist)
    ev = t.evaluate(va_dl)
    assert set(ev) == {"mse", "mae"} and ev["mse"] >= 0

    t2 = Trainer(_model(), torch.device("cpu"), tmp_path, max_epochs=3, log=lambda s: None)
    assert t2.resume()
    assert t2.epoch == 2 and len(t2.history) == 2
    hist2 = t2.fit(tr_dl, va_dl)
    assert len(hist2) == 3 and hist2[-1]["epoch"] == 2


def test_early_stopping(tmp_path):
    set_seed(0)
    tr_dl, va_dl = _loaders()
    t = Trainer(_model(), torch.device("cpu"), tmp_path, max_epochs=50, lr=0.0, patience=2, log=lambda s: None)
    hist = t.fit(tr_dl, va_dl)  # lr=0 never improves after epoch 0
    assert len(hist) == 3


def test_training_reduces_loss(tmp_path):
    set_seed(0)
    tr_dl, va_dl = _loaders()
    t = Trainer(_model(), torch.device("cpu"), tmp_path, max_epochs=8, lr=3e-3, log=lambda s: None)
    before = t.evaluate(va_dl)["mse"]
    t.fit(tr_dl, va_dl)
    assert t.evaluate(va_dl)["mse"] < before


def test_seed_reproducible():
    set_seed(5)
    a = torch.randn(3)
    set_seed(5)
    assert torch.equal(a, torch.randn(3))
    assert resolve_device("cpu").type == "cpu"
    assert peak_memory_mb(torch.device("cpu")) > 0


def test_config_merge(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model:\n  d_model: 32\ntrain:\n  max_epochs: 1\n")
    cfg = load_config(p)
    assert cfg["model"]["d_model"] == 32 and cfg["model"]["n_layers"] == 2
    assert cfg["train"]["max_epochs"] == 1 and cfg["train"]["lr"] == 5e-4
    tiny = load_config("configs/tiny.yaml")
    assert tiny["model"]["d_model"] == 64 and tiny["model"]["n_layers"] == 1
    assert tiny["train"]["max_epochs"] == 2 and tiny["data"]["max_rows"] == 2000

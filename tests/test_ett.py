"""Tests for sage.data.ett (need data/raw/*.csv; run scripts/download_data.py first)."""

import numpy as np
import pytest
import torch

from sage.data.ett import DATA_ROOT, ETTDataset, get_loaders, load_scaled, split_borders

L, H = 96, 96
NAMES = ["ETTh1", "ETTm1"]

pytestmark = pytest.mark.skipif(
    not all((DATA_ROOT / f"{n}.csv").exists() for n in NAMES),
    reason="ETT csv files missing; run scripts/download_data.py",
)


@pytest.fixture(scope="module", params=NAMES)
def datasets(request):
    return {s: ETTDataset(request.param, s, L, H) for s in ("train", "val", "test")}


def test_lengths(datasets):
    for split, ds in datasets.items():
        start, end = split_borders(ds.name, L)[split]
        assert len(ds) == (end - start) - L - H + 1


def test_standard_border_values():
    b = split_borders("ETTh1", L)
    assert b == {"train": (0, 8640), "val": (8640 - L, 11520), "test": (11520 - L, 14400)}
    bm = split_borders("ETTm1", L)
    assert bm == {"train": (0, 34560), "val": (34560 - L, 46080), "test": (46080 - L, 57600)}


def test_shapes_and_dtype(datasets):
    for ds in datasets.values():
        x, y = ds[0]
        assert x.shape == (L, 7) and y.shape == (H, 7)
        assert x.dtype == torch.float32 and y.dtype == torch.float32


def test_scaler_fit_on_train_only(datasets):
    tr = datasets["train"].data
    np.testing.assert_allclose(tr.mean(0), 0.0, atol=1e-4)
    np.testing.assert_allclose(tr.std(0), 1.0, atol=1e-3)
    for split in ("val", "test"):
        d = datasets[split].data
        # a scaler fit on this split would give exactly 0/1; train stats must not
        off = np.maximum(np.abs(d.mean(0)), np.abs(d.std(0) - 1.0))
        assert off.max() > 0.05, f"{split} looks standardised on itself"


def test_windows_contiguous(datasets):
    for ds in datasets.values():
        for i in (0, 1, len(ds) // 2, len(ds) - 2):
            x, y = ds[i]
            x_next, _ = ds[i + 1]
            # y starts right after x ends: y[0] is the row after x[-1]
            np.testing.assert_array_equal(y[0].numpy(), x_next[-1].numpy())
            full = torch.cat([x, y]).numpy()
            np.testing.assert_array_equal(full, ds.data[i : i + L + H])


def test_val_test_first_target_at_border(datasets):
    # the first val/test target starts exactly at the nominal border (x covers the L rows before it)
    name = datasets["train"].name
    full, borders, _ = load_scaled(name, L)
    for split, nominal in (("val", borders["train"][1]), ("test", borders["val"][1])):
        x, y = datasets[split][0]
        np.testing.assert_array_equal(y[0].numpy(), full[nominal])
        np.testing.assert_array_equal(x.numpy(), full[nominal - L : nominal])


def test_max_rows_proportional_split():
    b = split_borders("ETTh1", L, max_rows=2000)
    assert b == {"train": (0, 1200), "val": (1200 - L, 1600), "test": (1600 - L, 2000)}
    ds = ETTDataset("ETTh1", "train", L, H, max_rows=2000)
    assert len(ds) == 1200 - L - H + 1


def test_get_loaders_shuffle():
    tr, va, te = get_loaders("ETTh1", L, H, batch_size=8)
    assert isinstance(tr.sampler, torch.utils.data.RandomSampler)
    assert isinstance(va.sampler, torch.utils.data.SequentialSampler)
    assert isinstance(te.sampler, torch.utils.data.SequentialSampler)
    x, y = next(iter(tr))
    assert x.shape == (8, L, 7) and y.shape == (8, H, 7)

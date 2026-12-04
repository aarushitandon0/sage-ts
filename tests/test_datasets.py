"""Tests for the dataset registry in sage.data.ett (ETTh2/ETTm2, Weather, Exchange, ILI, ...)."""

import numpy as np
import pytest

from sage.data.ett import DATA_ROOT, DATASETS, ForecastDataset, dataset_names, get_spec, load_scaled, split_borders

L, H = 96, 96


def _have(name: str) -> bool:
    return (DATA_ROOT / f"{name}.csv").exists()


def test_registry_contents():
    assert {"ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "exchange_rate", "electricity", "traffic",
            "national_illness"} == set(dataset_names())
    with pytest.raises(ValueError, match="unknown dataset"):
        get_spec("nope")


def test_ett2_borders_equal_ett1():
    assert split_borders("ETTh2", L) == split_borders("ETTh1", L)
    assert split_borders("ETTm2", L) == split_borders("ETTm1", L)


@pytest.mark.parametrize("name", ["weather", "exchange_rate", "electricity", "traffic", "national_illness"])
def test_custom_split_is_7_1_2(name):
    n = DATASETS[name].n_rows
    b = split_borders(name, 24)
    n_train, n_test = int(n * 0.7), int(n * 0.2)
    assert b["train"] == (0, n_train)
    assert b["val"] == (n_train - 24, n - n_test)
    assert b["test"] == (n - n_test - 24, n)


@pytest.mark.parametrize(
    "name, expected",
    # published window counts at L=H=96 (as in the PatchTST / DLinear papers' data loaders)
    [("weather", (36696, 5175, 10444)), ("exchange_rate", (5120, 665, 1422)), ("ETTh2", (8449, 2785, 2785))],
)
def test_window_counts_match_literature(name, expected):
    if not _have(name):
        pytest.skip(f"{name}.csv missing; run scripts/download_data.py --datasets {name}")
    got = tuple(len(ForecastDataset(name, s, L, H)) for s in ("train", "val", "test"))
    assert got == expected


@pytest.mark.parametrize("name", ["weather", "exchange_rate", "national_illness", "ETTm2"])
def test_scaler_train_only_and_channels(name):
    if not _have(name):
        pytest.skip(f"{name}.csv missing")
    Lx = 36 if name == "national_illness" else L
    data, borders, _ = load_scaled(name, Lx)
    assert data.shape[1] == DATASETS[name].n_channels
    s, e = borders["train"]
    np.testing.assert_allclose(data[s:e].mean(0), 0.0, atol=1e-3)
    assert np.isfinite(data).all()


def test_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py --datasets weather"):
        load_scaled("weather", L, root=tmp_path)

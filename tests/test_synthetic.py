"""Tests for sage.data.synthetic."""

import numpy as np
import pytest

from sage.data.synthetic import (
    ECHO_LAG,
    SyntheticDataset,
    dilate,
    echo_only_windows,
    generate_task,
    split_series_ids,
)

L, H = 512, 96


@pytest.mark.parametrize("task", ["A", "B"])
def test_shapes(task):
    ds = SyntheticDataset(task, "train", L, H, seed=0, window_stride=50)
    x, y, m = ds[0]
    assert x.shape == (L, 1) and y.shape == (H, 1) and m.shape == (H,)
    assert m.dtype.is_floating_point is False
    assert len(ds) == 28 * len(range(0, 4000 - L - H + 1, 50))


@pytest.mark.parametrize("task", ["A", "B"])
def test_windows_match_series(task):
    ds = SyntheticDataset(task, "val", L, H, seed=1, window_stride=37)
    i = len(ds) // 2
    k, st = ds.index[i]
    x, y, m = ds[i]
    v = ds.series[k].values
    np.testing.assert_array_equal(x[:, 0].numpy(), v[st : st + L])
    np.testing.assert_array_equal(y[:, 0].numpy(), v[st + L : st + L + H])
    np.testing.assert_array_equal(m.numpy(), dilate(ds.series[k].target_pulse)[st + L : st + L + H])


def test_echo_exactly_450_after_primary():
    for s in generate_task("B", seed=0):
        assert len(s.echo_starts) > 0
        for e, src in zip(s.echo_starts, s.echo_sources):
            assert e - src == ECHO_LAG
            w = int(s.primary_pulse[src : src + 4].sum())
            # echo has the same width as its primary
            assert s.target_pulse[e : e + w].all()
            assert e + w == len(s.values) or not s.target_pulse[e + w]
        # every primary whose echo fits inside the series has one
        n_fit = sum(src + ECHO_LAG + 3 <= len(s.values) for src in s.spike_starts)
        assert len(s.echo_starts) >= n_fit
        # echoes never collide with primaries
        assert not (s.target_pulse & s.primary_pulse).any()


def test_periodic_spike_spacing():
    for s in generate_task("A", seed=0, n_series=10):
        gaps = np.diff(s.spike_starts)
        assert gaps.max() - gaps.min() <= 8  # constant K with +/-2 jitter on each end
        assert 146 <= gaps.min() and gaps.max() <= 254


def test_split_by_series_no_overlap():
    ids = split_series_ids(40, 6, 6)
    assert [len(ids[s]) for s in ("train", "val", "test")] == [28, 6, 6]
    assert not set(ids["train"]) & set(ids["val"])
    assert not set(ids["train"]) & set(ids["test"])
    assert not set(ids["val"]) & set(ids["test"])
    dss = {s: SyntheticDataset("B", s, L, H, seed=0, window_stride=200) for s in ("train", "val", "test")}
    firsts = {s: {tuple(ser.values[:20]) for ser in d.series} for s, d in dss.items()}
    assert not firsts["train"] & firsts["val"] and not firsts["train"] & firsts["test"]
    assert not firsts["val"] & firsts["test"]


def test_same_seed_same_data_different_seed_differs():
    a = SyntheticDataset("A", "test", L, H, seed=3, window_stride=100)
    b = SyntheticDataset("A", "test", L, H, seed=3, window_stride=100)
    c = SyntheticDataset("A", "test", L, H, seed=4, window_stride=100)
    np.testing.assert_array_equal(a[5][0].numpy(), b[5][0].numpy())
    assert not np.array_equal(a[5][0].numpy(), c[5][0].numpy())


def test_echo_only_helper_excludes_primaries():
    ds = SyntheticDataset("B", "test", L, H, seed=0, window_stride=2)
    flags = echo_only_windows(ds)
    assert flags.sum() > 20
    for i in np.flatnonzero(flags):
        k, st = ds.index[i]
        s = ds.series[k]
        h0, h1 = st + L, st + L + H
        assert s.target_pulse[h0:h1].any(), "flagged window has no echo"
        assert not s.primary_pulse[h0:h1].any(), "flagged window has a primary in the horizon"
        # the echo's source primary is visible in the lookback
        _, y, m = ds[i]
        assert m.any()
    # windows NOT flagged but with an echo must contain a primary near the horizon
    for i in np.flatnonzero(~flags)[:500]:
        k, st = ds.index[i]
        s = ds.series[k]
        h0, h1 = st + L, st + L + H
        if s.target_pulse[h0:h1].any():
            assert dilate(s.primary_pulse)[h0:h1].any()


def test_echo_only_rejects_task_a():
    with pytest.raises(ValueError):
        echo_only_windows(SyntheticDataset("A", "test", L, H, window_stride=500))


def test_calm_mask_excludes_primaries():
    ds = SyntheticDataset("B", "test", L, H, seed=0, window_stride=8)
    calm = ds.calm_masks()
    for i in range(len(ds)):
        k, st = ds.index[i]
        prim = ds.series[k].primary_pulse[st + L : st + L + H]
        assert not (calm[i] & prim).any()
        assert not (calm[i] & ds[i][2].numpy()).any()


def test_spike_component_and_blind_forecast():
    ds = SyntheticDataset("A", "test", L, H, seed=0, window_stride=50)
    for s in ds.series:
        comp = s.spike_component
        assert (np.abs(comp[~s.target_pulse]) < 1e-5).all()
        assert (comp[s.target_pulse] >= 4 - 1e-4).all()
    i = next(j for j in range(len(ds)) if ds[j][2].any())
    _, y, m = ds[i]
    blind = ds.spike_blind_forecast(i)
    calm = ~m.numpy()
    np.testing.assert_allclose(blind[calm, 0], y.numpy()[calm, 0], atol=1e-5)
    assert (y.numpy()[~calm, 0] - blind[~calm, 0]).max() >= 4 - 1e-4

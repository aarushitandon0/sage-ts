"""Tests for sage.utils.anomaly, sage.data.nab and experiments/anomaly_benchmark.py."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sage.data.nab import NAB_ROOT, load_nab, nab_names
from sage.utils.anomaly import DETECTORS, alarm_events, event_metrics, online_scores

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import anomaly_benchmark  # noqa: E402


def _series(T=2000, spikes=(1200, 1700), seed=0):
    rng = np.random.default_rng(seed)
    x = np.sin(2 * np.pi * np.arange(T) / 50) + 0.05 * rng.standard_normal(T)
    for s in spikes:
        x[s] += 6.0
    return x


@pytest.mark.parametrize("det", DETECTORS)
def test_scores_shape_and_spike_is_max(det):
    x = _series()
    s = online_scores(x, 96, det)
    assert s.shape == x.shape and np.all(s[:95] == 0)
    top = np.argsort(s)[-2:]
    assert set(top) == {1200, 1700}


@pytest.mark.parametrize("det", DETECTORS)
def test_scores_are_causal(det):
    x = _series()
    x2 = x.copy()
    x2[1500:] += np.random.default_rng(1).standard_normal(500) * 3
    np.testing.assert_allclose(online_scores(x, 96, det)[:1500], online_scores(x2, 96, det)[:1500], rtol=1e-5)


def test_bad_inputs():
    with pytest.raises(ValueError):
        online_scores(np.zeros(10), 96)
    with pytest.raises(ValueError):
        online_scores(np.zeros(200), 96, "nope")


def test_alarm_events_refractory():
    a = np.zeros(100, bool)
    a[[10, 11, 15, 50, 90]] = True
    np.testing.assert_array_equal(alarm_events(a, refractory=10), [10, 50, 90])


def test_event_metrics_hand_example():
    T = 1000
    scores = np.zeros(T)
    scores[:300] = np.linspace(0, 1, 300)  # probation: threshold ~1
    scores[[500, 800]] = 5.0  # one alarm inside the window, one outside
    label = np.zeros(T, bool)
    label[480:520] = True
    m = event_metrics(scores, label, [(480, 519), (600, 650)], probation=300, quantile=99.0, refractory=10)
    assert m["recall"] == 0.5 and m["precision"] == 0.5 and m["f1"] == pytest.approx(0.5)
    assert m["n_events"] == 2 and m["fa_per_1k"] == pytest.approx(1000 / 700)


def test_windows_before_probation_are_not_scored():
    scores = np.zeros(500)
    label = np.zeros(500, bool)
    label[10:20] = True
    m = event_metrics(scores, label, [(10, 19)], probation=100)
    assert m["n_windows"] == 0 and np.isnan(m["recall"])


def _fake_nab(root: Path) -> None:
    ts = pd.date_range("2014-01-01", periods=1500, freq="5min")
    x = _series(1500, spikes=(1000,))
    pd.DataFrame({"timestamp": ts, "value": x}).to_csv(root / "fake.csv", index=False)
    win = [[str(ts[990]), str(ts[1010])]]
    (root / "combined_windows.json").write_text(json.dumps({"realKnownCause/fake.csv": win, "other/x.csv": []}))


def test_load_nab_mask(tmp_path):
    _fake_nab(tmp_path)
    assert nab_names(tmp_path) == ["fake"]
    s = load_nab("fake", tmp_path)
    assert s.windows == [(990, 1010)] and s.label.sum() == 21 and s.probation == 225
    with pytest.raises(FileNotFoundError):
        load_nab("missing", tmp_path)


def test_benchmark_end_to_end(tmp_path):
    _fake_nab(tmp_path)
    df, cache = anomaly_benchmark.run(96, (99.0, 99.5), 96, root=str(tmp_path))
    assert len(df) == len(DETECTORS) * 2
    assert df.loc[df.detector == "wavelet", "recall"].eq(1.0).all()
    md = anomaly_benchmark.summary_markdown(df, 99.5, 96, 96)
    assert "SAGE-TS wavelet burstiness" in md and "Threshold sweep" in md
    out = anomaly_benchmark.plot_examples(cache, ["fake"], 99.5, 96, tmp_path / "f.png")
    assert out.exists()


@pytest.mark.skipif(not (NAB_ROOT / "combined_windows.json").exists(), reason="NAB not downloaded")
def test_real_nab_machine_temperature():
    s = load_nab("machine_temperature_system_failure")
    assert len(s.values) == 22695 and len(s.windows) == 4

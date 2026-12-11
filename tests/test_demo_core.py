"""Tests for app/demo_core.py and the Streamlit page (page test needs exported app/assets)."""

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from app import demo_core as dc
from tests.helpers import write_run

COLS = dc.ETT_COLUMNS


def _df(n: int = 200, **over) -> pd.DataFrame:
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(n, 7)), columns=COLS)
    df.insert(0, "date", pd.date_range("2018-01-01", periods=n, freq="h").astype(str))
    for k, v in over.items():
        df[k] = v
    return df


def _parse(df: pd.DataFrame, L: int = 96):
    return dc.parse_csv(io.BytesIO(df.to_csv(index=False).encode()), COLS, L)


def test_parse_ok_with_and_without_date():
    assert list(_parse(_df()).columns) == ["date"] + COLS
    assert list(_parse(_df().drop(columns="date")).columns) == COLS


@pytest.mark.parametrize("bad, msg", [
    (lambda: _df().drop(columns=["OT", "HUFL"]), re.escape("Missing column(s): HUFL, OT")),
    (lambda: _df(50), "50 rows but the model needs a lookback of 96"),
    (lambda: _df(OT=np.nan), "non-finite"),
    (lambda: _df(OT="abc"), "Non-numeric"),
    (lambda: _df().iloc[0:0], "no data rows"),
])
def test_parse_errors_are_readable(bad, msg):
    with pytest.raises(dc.DemoInputError, match=msg):
        _parse(bad())


def test_parse_not_a_csv():
    with pytest.raises(dc.DemoInputError):
        dc.parse_csv(io.BytesIO(b""), COLS, 96)


def test_max_start():
    assert dc.max_start(300, 96, 96) == (108, True)
    assert dc.max_start(150, 96, 96) == (54, False)


def _assets(tmp_path):
    write_run(tmp_path / "sage_ts", "sage_ts", "learned")
    write_run(tmp_path / "mamba_only", "mamba_only", None)
    _df().to_csv(tmp_path / "sample.csv", index=False)
    (tmp_path / "scaler.json").write_text(json.dumps({"columns": COLS, "mean": [1.0] * 7, "scale": [2.0] * 7}))
    (tmp_path / "thr.json").write_text(json.dumps({c: 8.0 for c in COLS}))
    cfg = {"checkpoint": str(tmp_path / "sage_ts"), "sample_csv": str(tmp_path / "sample.csv"),
           "baselines": {"mamba_only": str(tmp_path / "mamba_only"), "transformer_only": str(tmp_path / "missing")},
           "scaler": str(tmp_path / "scaler.json"), "thresholds": str(tmp_path / "thr.json")}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    return dc.load_assets(tmp_path / "cfg.yaml")


def test_load_assets_and_run_window(tmp_path):
    a = _assets(tmp_path)
    assert list(a.baselines) == ["mamba_only"]  # missing baseline checkpoint is silently optional
    raw = a.sample[COLS].to_numpy()
    res = dc.run_window(a, raw, 4)
    assert res.x.shape == (96, 7) and res.truth.shape == (96, 7)
    assert set(res.forecasts) == {"sage_learned", "mamba_only"} and res.gates.shape == (1, 7, 11)
    np.testing.assert_allclose(res.x, (raw[4:100] - 1.0) / 2.0)
    assert set(dc.scores(res)["model"]) == {"sage_learned", "mamba_only"}


def test_no_truth_and_no_horizon_leak(tmp_path):
    a = _assets(tmp_path)
    raw = a.sample[COLS].to_numpy()[:150]
    assert dc.run_window(a, raw, 54).truth is None
    r1 = dc.run_window(a, raw, 0)
    raw2 = raw.copy()
    raw2[96:] += 100.0  # changing rows after the lookback must not change forecast or burstiness
    r2 = dc.run_window(a, raw2, 0)
    np.testing.assert_allclose(r1.forecasts["sage_learned"], r2.forecasts["sage_learned"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(r1.burstiness, r2.burstiness, rtol=1e-5, atol=1e-5)


def test_missing_checkpoint_message(tmp_path):
    cfg = {"checkpoint": str(tmp_path / "nope"), "scaler": "", "thresholds": "", "sample_csv": ""}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(FileNotFoundError, match="export_demo_assets"):
        dc.load_assets(tmp_path / "cfg.yaml")


ASSETS = Path(dc.REPO_ROOT / "app" / "assets" / "sage_ts" / "best.pt")


@pytest.mark.skipif(not ASSETS.exists(), reason="run scripts/export_demo_assets.py")
def test_streamlit_page_runs_and_reports_bad_upload():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(dc.REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception and not at.error
    assert any("not guaranteed to follow it" in m.value for m in at.markdown)
    at.radio[0].set_value("Upload CSV").run()  # no file yet: an info hint, not an error
    assert not at.exception and any("Upload a CSV" in i.value for i in at.info)

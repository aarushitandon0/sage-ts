"""End-to-end check of the stage A -> stage B pipeline used by notebooks/colab_upgrade.ipynb (tiny data and models)."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from sage.data.ett import DATA_ROOT

needs_data = pytest.mark.skipif(not (DATA_ROOT / "ETTh1.csv").exists(), reason="run scripts/download_data.py")

TINY = """data:
  max_rows: 2000
  batch_size: 32
model:
  d_model: 16
  n_layers: 1
  d_ff: 32
  n_heads: 2
  dropout: {do}
train:
  lr: {lr}
  max_epochs: 1
  patience: 1
  max_train_batches: 2
grid:
  datasets: [{datasets}]
  models: [{models}]
  routers: [{routers}]
  L: [96]
  H: [96]
  seeds: [{seeds}]
  extra: []
"""


def _run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, capture_output=True, text=True)


@needs_data
def test_protocol_then_final_grid_then_variant(tmp_path):
    cfgs = []
    for name, lr, do in (("pA", "5.0e-4", 0.1), ("pB", "1.0e-4", 0.3)):
        c = tmp_path / f"{name}.yaml"
        c.write_text(TINY.format(do=do, lr=lr, datasets="ETTh1", models="dlinear, transformer_only, sage_ts",
                                 routers="wavelet_calibrated", seeds="0"))
        _run("experiments/run_grid.py", "--config", c, "--results-dir", tmp_path / "protocol" / name, "--device", "cpu")
        cfgs.append(c)
    sel = tmp_path / "protocol" / "selected_protocol.json"
    _run("experiments/select_by_val.py", "protocol", "--configs", *cfgs, "--results-root", tmp_path / "protocol",
         "--out", sel)
    proto = json.loads(sel.read_text())
    assert proto["name"] in ("pA", "pB")

    final = tmp_path / "final.yaml"
    final.write_text(TINY.format(do=0.0, lr="1.0e-3", datasets="ETTh1, ETTh2",
                                 models="transformer_only, transformer_only+lin, sage_ts+lin, sage_ts+lin+pm",
                                 routers="wavelet_calibrated, learned_balanced, random", seeds="0, 1"))
    out = tmp_path / "final"
    _run("experiments/run_grid.py", "--config", final, "--results-dir", out, "--device", "cpu", "--protocol", sel)
    df = pd.read_csv(out / "results.csv")
    assert len(df) == 2 * 2 * (2 + 3 + 3)
    meta = json.loads((out / "ckpt" / "ETTh1_sage_wavelet_calibrated_lin_pm_L96_H96_s0" / "meta.json").read_text())
    assert meta["train_cfg"]["lr"] == proto["overrides"]["train"]["lr"]  # the protocol really was applied
    assert meta["model_cfg"]["dropout"] == proto["overrides"]["model"]["dropout"]

    _run("experiments/select_by_val.py", "variant", "--csv", out / "results.csv", "--dev", "ETTh1",
         "--out", out / "selected_variant.json", "--summary", out / "final_summary.md")
    chosen = json.loads((out / "selected_variant.json").read_text())["label"]
    assert chosen.startswith("sage_") and "random" not in chosen
    md = (out / "final_summary.md").read_text(encoding="utf-8")
    assert "ETTh2 (held-out)" in md and "ETTh1 (dev)" in md
    _run("experiments/make_tables.py", "--csv", out / "results.csv")
    assert "SAGE-TS (wavelet, calibrated) + linear, param-matched" in (out / "tables.md").read_text(encoding="utf-8")

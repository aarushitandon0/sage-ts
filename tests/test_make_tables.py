"""Tests for experiments/make_tables.py."""

import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import make_tables as mt  # noqa: E402


def _csv(tmp_path):
    rows = []
    for seed, (m_mse, s_mse) in enumerate([(0.42, 0.38), (0.46, 0.40)]):
        rows.append(dict(run_id=f"m{seed}", dataset="ETTh1", model="mamba_only", router="", L=96, H=96, seed=seed,
                         mse=m_mse, mae=0.5))
        rows.append(dict(run_id=f"s{seed}", dataset="ETTh1", model="sage_ts", router="learned", L=96, H=96, seed=seed,
                         mse=s_mse, mae=0.6))
    rows.append(dict(run_id="long", dataset="ETTh1", model="mamba_only", router="", L=336, H=96, seed=0, mse=0.5, mae=0.55))
    p = tmp_path / "results.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_aggregate_mean_std_and_labels(tmp_path):
    agg = mt.aggregate(mt.load_results(_csv(tmp_path)))
    r = agg[(agg["label"] == "mamba_only") & (agg["L"] == 96)].iloc[0]
    assert abs(r.mse_mean - 0.44) < 1e-9
    assert abs(r.mse_std - 0.04 / 2**0.5) < 1e-9  # sample std (ddof=1) of [0.42, 0.46]
    assert r.n == 2
    assert set(agg["label"]) == {"mamba_only", "sage_learned"}
    assert pd.isna(agg[agg["L"] == 336].iloc[0].mse_std)  # single seed: no std


def test_tables_bold_best_and_pm(tmp_path):
    p = _csv(tmp_path)
    subprocess.run([sys.executable, "experiments/make_tables.py", "--csv", str(p)], check=True)
    md = (tmp_path / "tables.md").read_text(encoding="utf-8")
    tex = (tmp_path / "tables.tex").read_text(encoding="utf-8")
    main_md, long_md = md.split("### Long-lookback")
    rows = {l.split("|")[1].strip(): l.split("|")[2:-1] for l in main_md.splitlines() if l.startswith("| ") and "Model" not in l}
    mamba_mse, mamba_mae = (c.strip() for c in rows["Mamba-only"])
    sage_mse, sage_mae = (c.strip() for c in rows["SAGE-TS (learned)"])
    assert mamba_mse == "0.440 ± 0.028" and not mamba_mse.startswith("**")
    assert sage_mse == "**0.390 ± 0.014**"  # lowest MSE
    assert mamba_mae == "**0.500 ± 0.000**" and not sage_mae.startswith("**")  # lowest MAE
    assert "0.500" in long_md and "±" not in long_md
    assert "\\textbf{" in tex and "\\toprule" in tex and "$\\pm$" in tex


def test_fmt():
    assert mt.fmt(0.4, float("nan"), True, False) == "**0.400**"
    assert mt.fmt(0.4, 0.01, False, True) == "0.400 $\\pm$ 0.010"

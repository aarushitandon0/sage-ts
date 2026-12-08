"""Tests for experiments/select_by_val.py (validation-only selection of protocol and SAGE-TS variant)."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import select_by_val as sv  # noqa: E402


def _row(dataset, model, router, val, test, seed=0, tags=""):
    return dict(run_id=f"{dataset}_{model}_{router}_{tags}_{seed}", dataset=dataset, model=model, router=router,
                L=96, H=96, seed=seed, mse=test, mae=test, best_val_mse=val, params=1, tags=tags)


def _protocol(tmp_path, name, lr, dropout, vals):
    cfg = tmp_path / f"{name}.yaml"
    cfg.write_text(f"model:\n  dropout: {dropout}\ntrain:\n  lr: {lr}\n  max_epochs: 30\n  patience: 5\n")
    d = tmp_path / "res" / name
    d.mkdir(parents=True)
    rows = [_row(ds, m, r, v, test=1.0 - v) for (ds, m, r), v in vals.items()]  # test anti-correlated on purpose
    pd.DataFrame(rows).to_csv(d / "results.csv", index=False)
    return cfg


def test_protocol_selected_by_validation_averaged_over_models(tmp_path):
    # p_sage helps only SAGE a lot; p_all helps every model a bit: the mean relative val picks p_all
    keys = [("ETTh1", "mamba_only", ""), ("ETTh1", "transformer_only", ""), ("ETTh1", "sage_ts", "wavelet_calibrated")]
    a = _protocol(tmp_path, "p_sage", 5.0e-4, 0.1, dict(zip(keys, [0.80, 0.80, 0.50])))
    b = _protocol(tmp_path, "p_all", 1.0e-4, 0.3, dict(zip(keys, [0.70, 0.70, 0.60])))
    out = tmp_path / "sel.json"
    sel = sv.select_protocol([a, b], tmp_path / "res", out)
    assert sel["name"] == "p_all"
    saved = json.loads(out.read_text())
    assert saved["overrides"] == {"train": {"lr": 1.0e-4, "weight_decay": 0.01, "max_epochs": 30, "patience": 5},
                                  "model": {"dropout": 0.3}}
    assert saved["scores"]["p_all"] < saved["scores"]["p_sage"]


def test_protocol_selection_refuses_incomplete_sweeps(tmp_path):
    keys = [("ETTh1", "mamba_only", ""), ("ETTh1", "transformer_only", "")]
    a = _protocol(tmp_path, "pa", 5.0e-4, 0.1, dict(zip(keys, [0.8, 0.8])))
    b = _protocol(tmp_path, "pb", 1.0e-4, 0.3, dict(zip(keys[:1], [0.7])))
    with pytest.raises(ValueError, match="missing"):
        sv.select_protocol([a, b], tmp_path / "res", tmp_path / "sel.json")


def _final_csv(tmp_path):
    rows = []
    for seed in (0, 1):
        for ds in ("ETTh1", "exchange_rate", "ETTm1"):
            held = ds == "ETTm1"
            rows += [
                _row(ds, "transformer_only", "", 0.50, 0.40, seed),
                _row(ds, "dlinear", "", 0.52, 0.41, seed),
                # variant A: best on dev validation, worse on test; variant B: the opposite
                _row(ds, "sage_ts", "wavelet_prior", 0.45, 0.45 if not held else 0.30, seed, "lin"),
                _row(ds, "sage_ts", "learned_balanced", 0.49, 0.30, seed, "lin"),
                _row(ds, "sage_ts", "random", 0.10, 0.10, seed, "lin"),  # control: never selectable
            ]
    p = tmp_path / "results.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_variant_selected_on_dev_validation_only(tmp_path):
    p = _final_csv(tmp_path)
    sel = sv.select_variant(p, dev=["ETTh1", "exchange_rate"], out=tmp_path / "v.json")
    assert sel["label"] == "sage_wavelet_prior_lin"  # val wins even though its dev TEST is worse
    assert "sage_random_lin" not in sel["scores"]  # routing control excluded


def test_variant_selection_ignores_held_out_dataset(tmp_path):
    p = _final_csv(tmp_path)
    df = pd.read_csv(p)
    df.loc[(df.dataset == "ETTm1") & (df.router == "learned_balanced"), "best_val_mse"] = 0.0001
    df.to_csv(p, index=False)
    assert sv.select_variant(p, dev=["ETTh1", "exchange_rate"], out=tmp_path / "v.json")["label"] == \
        "sage_wavelet_prior_lin"


def test_summary_reports_selected_variant_honestly(tmp_path):
    p = _final_csv(tmp_path)
    sel = sv.select_variant(p, dev=["ETTh1", "exchange_rate"], out=tmp_path / "v.json")
    md = sv.summary_markdown(p, sel["label"], dev=["ETTh1", "exchange_rate"])
    assert "held-out" in md and "ETTm1" in md
    assert "SAGE-TS (wavelet prior) + linear" in md
    # on dev the selected SAGE (test 0.45) loses to Transformer-only (0.40): reported as a loss (+0.050)
    assert "+0.050" in md

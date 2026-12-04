"""Tests for experiments/run_grid.py and sage.utils.checkpoint (run_one needs data/raw/ETTh1.csv)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import run_grid as rg  # noqa: E402

from sage.data.ett import DATA_ROOT  # noqa: E402
from sage.utils.checkpoint import load_run_model, split_label  # noqa: E402
from sage.utils.config import load_config  # noqa: E402
from tests.helpers import write_run  # noqa: E402

needs_data = pytest.mark.skipif(not (DATA_ROOT / "ETTh1.csv").exists(), reason="run scripts/download_data.py")


def test_midsem_grid_size_and_extra():
    specs = rg.build_specs(load_config("configs/midsem.yaml"))
    assert len(specs) == 43 == len({s.run_id for s in specs})
    main = [s for s in specs if s.L == 96]
    assert len(main) == 2 * 2 * 2 * 5  # datasets x H x seeds x (2 baselines + 3 routers)
    extra = [s for s in specs if s.L == 336]
    assert {(s.dataset, s.H, s.seed, s.label) for s in extra} == {
        ("ETTh1", 96, 0, l) for l in ("mamba_only", "transformer_only", "sage_learned")
    }
    assert "random" not in {s.router for s in specs}
    assert specs[0].seed == 0 and all(s.seed == 0 for s in specs[:20])  # seed 0 completes first
    assert specs[0].run_id == "ETTh1_mamba_only_L96_H96_s0"


def test_midsem_hyperparameters():
    cfg = load_config("configs/midsem.yaml")
    assert (cfg["model"]["d_model"], cfg["model"]["n_layers"], cfg["data"]["batch_size"]) == (128, 2, 32)
    assert (cfg["train"]["max_epochs"], cfg["train"]["patience"]) == (20, 3)


def test_midsem_routers_companion_grid():
    # random control + the two router fixes at the midsem size; merged with midsem via scripts/merge_grids.py
    base, comp = load_config("configs/midsem.yaml"), load_config("configs/midsem_routers.yaml")
    for k in ("data", "model", "train"):
        assert comp[k] == base[k]
    specs = rg.build_specs(comp)
    assert len(specs) == 24 == len({s.run_id for s in specs})  # 2 datasets x 2 H x 2 seeds x 3 routers
    assert {s.router for s in specs} == {"random", "wavelet_calibrated", "wavelet_prior"}
    assert {s.model for s in specs} == {"sage_ts"}
    assert not {s.run_id for s in specs} & {s.run_id for s in rg.build_specs(base)}


def test_variant_tags_in_grid_and_extra():
    cfg = load_config(None)
    cfg["grid"].update(datasets=["ETTh1"], H=[96], seeds=[0], models=["transformer_only+lin", "sage_ts+lin+pm"],
                       routers=["wavelet_prior"], extra=[{"dataset": "ETTh1", "L": 96, "H": 96, "seeds": [0],
                                                          "variants": ["sage_wavelet_calibrated", "mamba_only_lin"]}])
    specs = rg.build_specs(cfg)
    assert [s.run_id for s in specs] == [
        "ETTh1_transformer_only_lin_L96_H96_s0", "ETTh1_sage_wavelet_prior_lin_pm_L96_H96_s0",
        "ETTh1_sage_wavelet_calibrated_L96_H96_s0", "ETTh1_mamba_only_lin_L96_H96_s0"]
    assert specs[1].tags == ("lin", "pm") and specs[2].tags == ()
    cfg["grid"]["models"] = ["dlinear+lin"]
    with pytest.raises(ValueError):
        rg.build_specs(cfg)


def test_append_row_refuses_to_drop_tags_in_old_csv(tmp_path):
    path = tmp_path / "results.csv"
    old = [f for f in rg.FIELDS if f != "tags"]
    path.write_text(",".join(old) + "\n")
    row = {k: 1 for k in rg.FIELDS}
    rg.append_row(path, {**row, "run_id": "a", "tags": ""})  # nothing lost: written in the old layout
    assert path.read_text().splitlines()[0] == ",".join(old)
    with pytest.raises(ValueError, match="tags"):
        rg.append_row(path, {**row, "run_id": "b", "tags": "lin"})


def test_apply_protocol_overrides_only_known_keys():
    cfg = load_config("configs/protocol_lr1e-4_do0.3.yaml")
    out = rg.apply_protocol(load_config(None), {"train": {"lr": 1e-4, "max_epochs": 30}, "model": {"dropout": 0.3}})
    assert (out["train"]["lr"], out["train"]["max_epochs"], out["model"]["dropout"]) == (1e-4, 30, 0.3)
    assert (cfg["train"]["lr"], cfg["model"]["dropout"]) == (1e-4, 0.3)
    with pytest.raises(KeyError):
        rg.apply_protocol(load_config(None), {"train": {"lrr": 1}})
    with pytest.raises(KeyError):
        rg.apply_protocol(load_config(None), {"grid": {"seeds": [5]}})  # a protocol may not change the grid


def test_protocol_and_final_grids():
    from pathlib import Path
    protos = sorted(Path("configs").glob("protocol_*.yaml"))
    assert len(protos) == 4
    settings = set()
    for p in protos:
        cfg = load_config(p)
        settings.add((cfg["train"]["lr"], cfg["model"]["dropout"]))
        assert (cfg["train"]["max_epochs"], cfg["train"]["patience"]) == (30, 5)
        assert cfg["model"]["d_model"] == 64 and cfg["grid"]["seeds"] == [0]
        specs = rg.build_specs(cfg)
        assert {s.label for s in specs} == {"dlinear", "mamba_only", "transformer_only", "sage_wavelet_calibrated"}
        assert len(specs) == 12  # 3 dev datasets x 4 models; ETTm1 (held out) is never used for selection
        assert "ETTm1" not in {s.dataset for s in specs}
    assert settings == {(5e-4, 0.1), (5e-4, 0.3), (1e-4, 0.1), (1e-4, 0.3)}
    final = load_config("configs/final_small.yaml")
    specs = rg.build_specs(final)
    labels = {s.label for s in specs}
    routers = ("wavelet_calibrated", "wavelet_prior", "learned_balanced", "random")
    assert labels == {"dlinear", "mamba_only", "transformer_only", "transformer_only_lin",
                      "sage_wavelet_calibrated"} | {f"sage_{r}_lin" for r in routers} | {f"sage_{r}_lin_pm" for r in routers}
    assert {s.dataset for s in specs} == {"ETTh1", "ETTh2", "exchange_rate", "ETTm1"}
    assert len(specs) == 4 * 3 * 13 == len({s.run_id for s in specs})


def test_every_config_has_numeric_train_and_model_values():
    # PyYAML reads "5e-4" (no decimal point) as a STRING; this guards every config against that
    from pathlib import Path
    for p in sorted(Path("configs").glob("*.yaml")):
        cfg = load_config(p)
        for section in ("train", "model"):
            for k, v in cfg[section].items():
                assert v is None or isinstance(v, (int, float)), f"{p.name}: {section}.{k} = {v!r}"


def test_filter_terms_are_anded():
    specs = rg.build_specs(load_config("configs/midsem.yaml"))
    sel = rg.filter_specs(specs, "ETTh1,sage_learned,H96")
    assert {s.run_id for s in sel} == {
        "ETTh1_sage_learned_L96_H96_s0", "ETTh1_sage_learned_L96_H96_s1", "ETTh1_sage_learned_L336_H96_s0"}
    assert rg.filter_specs(specs, None) == specs
    assert rg.filter_specs(specs, "L336,ETTm1") == []


def test_csv_append_and_done(tmp_path):
    path = tmp_path / "sub" / "results.csv"
    assert rg.read_done(path) == set()
    row = {k: 1 for k in rg.FIELDS}
    rg.append_row(path, {**row, "run_id": "a"})
    rg.append_row(path, {**row, "run_id": "b"})
    assert rg.read_done(path) == {"a", "b"}
    assert path.read_text().count("run_id") == 1  # header written once


def test_window_counts_match_readme():
    assert rg.split_windows("ETTh1", 96, 96) == (8449, 2785)
    assert rg.split_windows("ETTm1", 96, 96) == (34369, 11425)


def test_split_label_roundtrip():
    assert split_label("mamba_only") == ("mamba_only", None)
    assert split_label("sage_length_based") == ("sage_ts", "length_based")
    for router in ("learned", "wavelet_only", "length_based", "random"):
        spec = rg.RunSpec("ETTh1", "sage_ts", router, 96, 96, 0)
        assert split_label(spec.label) == ("sage_ts", router)


def test_load_run_model_roundtrip(tmp_path):
    for model, router in (("sage_ts", "wavelet_only"), ("mamba_only", None), ("transformer_only", None)):
        m, meta = write_run(tmp_path / f"{model}", model, router)
        loaded, meta2 = load_run_model(tmp_path / f"{model}", "cpu")
        x = torch.randn(2, 96, 7)
        assert meta2["model"] == model and not loaded.training
        assert torch.allclose(m.eval()(x), loaded(x), atol=1e-6)


@needs_data
def test_run_one_and_resume(tmp_path):
    cfg = load_config("configs/tiny.yaml")
    cfg["model"].update(d_model=16, d_ff=32, n_heads=2)
    cfg["train"].update(max_epochs=1, max_train_batches=2)
    spec = rg.RunSpec("ETTh1", "transformer_only", None, 96, 96, 0)
    row = rg.run_one(spec, cfg, torch.device("cpu"), tmp_path, resume=False)
    assert set(row) == set(rg.FIELDS) and row["epochs_run"] == 1 and row["mse"] > 0
    ck = tmp_path / "ckpt" / spec.run_id
    assert {p.name for p in ck.iterdir()} >= {"best.pt", "last.pt", "meta.json", "history.json"}
    cfg["train"]["max_epochs"] = 2  # an "interrupted" run continues instead of restarting
    row2 = rg.run_one(spec, cfg, torch.device("cpu"), tmp_path, resume=True)
    assert row2["epochs_run"] == 2


@needs_data
def test_run_one_with_tags_roundtrips_through_checkpoint(tmp_path):
    cfg = load_config("configs/tiny.yaml")
    cfg["model"].update(d_model=16, d_ff=32, n_heads=2)
    cfg["train"].update(max_epochs=1, max_train_batches=2)
    spec = rg.RunSpec("ETTh1", "sage_ts", "learned_balanced", 96, 96, 0, ("lin", "pm"))
    row = rg.run_one(spec, cfg, torch.device("cpu"), tmp_path, resume=False)
    assert row["tags"] == "lin+pm" and row["run_id"] == "ETTh1_sage_learned_balanced_lin_pm_L96_H96_s0"
    model, meta = load_run_model(tmp_path / "ckpt" / spec.run_id, "cpu")
    assert meta["tags"] == ["lin", "pm"] and meta["train_cfg"]["max_epochs"] == 1
    assert model.linear is not None and sum(p.numel() for p in model.parameters()) == row["params"]

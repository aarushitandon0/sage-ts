"""Tests for scripts/merge_grids.py."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import merge_grids as mg  # noqa: E402


def _grid(root: Path, name: str, run_ids: list[str], params: int = 10) -> Path:
    d = root / name
    for r in run_ids:
        (d / "ckpt" / r).mkdir(parents=True)
        (d / "ckpt" / r / "best.pt").write_bytes(b"x" + r.encode())
    model = "sage_ts"
    rows = [dict(run_id=r, dataset="ETTh1", model=model, router="learned", L=96, H=96,
                 seed=int(r[-1]), mse=0.4, mae=0.4, params=params) for r in run_ids]
    pd.DataFrame(rows).to_csv(d / "results.csv", index=False)
    return d


def test_merge_concatenates_rows_and_copies_checkpoints(tmp_path):
    a = _grid(tmp_path, "a", ["run_s0"])
    b = _grid(tmp_path, "b", ["run_s1", "run_s2"])
    out = tmp_path / "merged"
    df = mg.merge_grids([a, b], out)
    assert len(df) == 3
    assert list(pd.read_csv(out / "results.csv")["run_id"]) == ["run_s0", "run_s1", "run_s2"]
    for r in ["run_s0", "run_s1", "run_s2"]:
        assert (out / "ckpt" / r / "best.pt").read_bytes() == b"x" + r.encode()


def test_merge_rejects_duplicate_run_ids(tmp_path):
    a = _grid(tmp_path, "a", ["run_s0"])
    b = _grid(tmp_path, "b", ["run_s0"])
    with pytest.raises(ValueError, match="duplicate"):
        mg.merge_grids([a, b], tmp_path / "merged")


def test_merge_rejects_param_mismatch_across_seeds(tmp_path):
    a = _grid(tmp_path, "a", ["run_s0"], params=10)
    b = _grid(tmp_path, "b", ["run_s1"], params=11)
    with pytest.raises(ValueError, match="params"):
        mg.merge_grids([a, b], tmp_path / "merged")


def test_merge_rejects_missing_checkpoint(tmp_path):
    a = _grid(tmp_path, "a", ["run_s0"])
    (a / "ckpt" / "run_s0" / "best.pt").unlink()
    with pytest.raises(FileNotFoundError):
        mg.merge_grids([a], tmp_path / "merged")


def test_merge_refuses_nonempty_output(tmp_path):
    a = _grid(tmp_path, "a", ["run_s0"])
    out = tmp_path / "merged"
    out.mkdir()
    (out / "something").write_text("keep me")
    with pytest.raises(FileExistsError):
        mg.merge_grids([a], out)


def test_merge_groups_by_tags_and_reads_old_csv_without_tags(tmp_path):
    a = _grid(tmp_path, "a", ["run_s0"], params=10)  # old layout: no tags column
    b = tmp_path / "b"
    for r, tags, n in [("pm_s1", "lin+pm", 5), ("lin_s1", "lin", 12)]:
        (b / "ckpt" / r).mkdir(parents=True)
        (b / "ckpt" / r / "best.pt").write_bytes(b"x")
    pd.DataFrame([dict(run_id=r, dataset="ETTh1", model="sage_ts", router="learned", L=96, H=96, seed=1,
                       mse=0.4, mae=0.4, params=n, tags=t) for r, t, n in
                  [("pm_s1", "lin+pm", 5), ("lin_s1", "lin", 12)]]).to_csv(b / "results.csv", index=False)
    df = mg.merge_grids([a, b], tmp_path / "merged")  # three sizes, three different tag groups: no error
    assert len(df) == 3 and list(df["tags"].fillna("")) == ["", "lin+pm", "lin"]

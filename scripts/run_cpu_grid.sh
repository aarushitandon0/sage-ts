#!/usr/bin/env bash
# Run configs/cpu_full.yaml on a multi-core CPU as 7 parallel shards (2 torch threads each),
# then merge the per-shard results.csv files and write tables.
#
# Usage (from the repo root, Git Bash / Linux / macOS):
#   bash scripts/run_cpu_grid.sh            # PY defaults to .venv/Scripts/python or .venv/bin/python
# Finished runs are skipped on restart (each shard has its own results.csv); --resume continues
# interrupted runs from last.pt.
set -u
PY=${PY:-$( [ -x .venv/Scripts/python ] && echo .venv/Scripts/python || echo .venv/bin/python )}
CFG=configs/cpu_full.yaml
OUT=results/cpu_full
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} PYTHONUNBUFFERED=1
mkdir -p "$OUT"

shard() {  # shard <name> <filter> [<filter> ...]: run the filters one after another into one results dir
  local name=$1; shift
  for f in "$@"; do
    echo "### filter $f"
    "$PY" experiments/run_grid.py --config "$CFG" --results-dir "$OUT/$name" --filter "$f" --device cpu --resume
  done >"$OUT/$name.log" 2>&1
}

shard ETTh1_sage   "ETTh1_sage_learned" "ETTh1_sage_wavelet_only" &
shard ETTh1_sage2  "ETTh1_sage_length_based" "ETTh1_sage_random" &
shard ETTh1_base   "ETTh1_dlinear" "ETTh1_mamba_only" "ETTh1_transformer_only" &
shard ETTh2_sage   "ETTh2_sage_learned" "ETTh2_sage_wavelet_only" &
shard ETTh2_sage2  "ETTh2_sage_length_based" "ETTh2_sage_random" &
shard ETTh2_base   "ETTh2_dlinear" "ETTh2_mamba_only" "ETTh2_transformer_only" &
shard exchange     "exchange_rate_" &
wait

"$PY" - "$OUT" <<'EOF'
import sys, pandas as pd, pathlib
out = pathlib.Path(sys.argv[1])
parts = [pd.read_csv(p) for p in sorted(out.glob("*/results.csv"))]
df = pd.concat(parts).drop_duplicates("run_id", keep="last")
df.to_csv(out / "results.csv", index=False)
print(f"merged {len(df)} runs -> {out / 'results.csv'}")
EOF
"$PY" experiments/make_tables.py --csv "$OUT/results.csv"

#!/usr/bin/env bash
# Run the full mid-sem grid on a Kaggle GPU notebook (Settings -> Internet ON, Accelerator -> GPU).
#
#   bash scripts/kaggle_run.sh        # optionally REPO_URL=... to override
#
# Everything is written under <repo>/results/ (results.csv, ckpt/, tables.md, tables.tex).
# The grid is resumable: rerun the same command after a session restart and finished runs are skipped
# (this only helps if results/ survived, e.g. the notebook was saved/committed or the repo dir persisted).
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/aarushitandon0/sage-ts.git}"
WORK_DIR="${WORK_DIR:-/kaggle/working}"
REPO_DIR="${REPO_DIR:-$WORK_DIR/sagets}"

if [ -d "$REPO_DIR/.git" ]; then
  git -C "$REPO_DIR" pull --ff-only
else
  git clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"

# Kaggle images ship a CUDA build of torch; pip keeps it because requirements.txt only says "torch".
python -m pip install -q -r requirements.txt
python -m pip install -q -e .
python scripts/download_data.py

python experiments/run_grid.py --config configs/midsem.yaml --device cuda --resume
python experiments/make_tables.py --csv results/results.csv
echo "done: see $REPO_DIR/results/results.csv, tables.md, tables.tex"

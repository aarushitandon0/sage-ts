#!/usr/bin/env bash
# Run a grid on a Google Colab GPU, keeping results on Google Drive so a disconnect loses nothing.
#
# In a Colab notebook (Runtime -> Change runtime type -> GPU):
#   from google.colab import drive; drive.mount('/content/drive')
#   !git clone https://github.com/aarushitandon0/sage-ts.git /content/sagets
#   !bash /content/sagets/scripts/colab_run.sh                       # full mid-sem grid
#   !CONFIG=configs/extended.yaml bash /content/sagets/scripts/colab_run.sh   # more datasets
# After a disconnect: mount Drive again and rerun the same cell; finished runs are skipped and the
# interrupted run continues from its last.pt (--resume).
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/sagets}"
CONFIG="${CONFIG:-configs/midsem.yaml}"
DRIVE_RESULTS="${DRIVE_RESULTS:-/content/drive/MyDrive/sagets_results/$(basename "$CONFIG" .yaml)}"

if [ ! -d /content/drive/MyDrive ]; then
  echo "Google Drive is not mounted; run drive.mount('/content/drive') first" >&2
  exit 1
fi
cd "$REPO_DIR"
git pull --ff-only || true
python -m pip install -q mambapy==1.2.0 pyyaml tqdm   # Colab already has torch (CUDA), numpy, pandas, sklearn
python -m pip install -q -e . --no-deps
python scripts/download_data.py --all

mkdir -p "$DRIVE_RESULTS"
python experiments/run_grid.py --config "$CONFIG" --results-dir "$DRIVE_RESULTS" --device cuda --resume
python experiments/make_tables.py --csv "$DRIVE_RESULTS/results.csv"
echo "done: results in $DRIVE_RESULTS (results.csv, tables.md, tables.tex, ckpt/)"

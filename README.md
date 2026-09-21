# SAGE-TS

Time series forecaster that routes patches between a Mamba expert (calm segments) and a
Transformer expert (bursty segments) using a wavelet burstiness score computed from the
input window. See `CLAUDE.md` for scope and rules.

## Setup

```bash
py -3.11 -m venv .venv            # or python3.11 -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e .
python scripts/download_data.py   # ETTh1.csv, ETTm1.csv -> data/raw/
pytest
```

## Data

`sage/data/ett.py` uses the standard Informer/Autoformer borders (ETTh1: 12/4/4 months of
hourly rows; ETTm1: same x4). Val/test start `L` rows early so the first target window has a
full lookback. The StandardScaler is fit on train rows only. Metrics are on this scaled space.

`python scripts/count_windows.py` prints window counts (L=96, H=96):

| dataset | train | val | test |
|---|---|---|---|
| ETTh1 | 8449 | 2785 | 2785 |
| ETTm1 | 34369 | 11425 | 11425 |

`configs/tiny.yaml` (smoke test) uses only the first 2000 rows, split 12:4:4 inside them
(1200 train rows); every full run uses the exact standard borders.

## Layout

| path | what |
|---|---|
| `sage/data/ett.py` | ETT datasets, train-only scaler, `get_loaders` |
| `sage/data/synthetic.py` | Task A (periodic spike) / Task B (spike echo), split by series, echo-only helper |
| `sage/models/revin.py`, `patching.py` | RevIN, `make_patches` |
| `sage/models/wavelet.py` | causal stationary Haar details, burstiness per step / per patch (max) |
| `sage/models/experts.py` | `MambaExpert` (mambapy `MambaBlock`), `TransformerExpert` |
| `sage/models/baselines.py` | `PatchForecaster` (mamba_only, transformer_only) |
| `sage/models/sage_ts.py` | `SAGETS` with routers learned / wavelet_only / length_based / random |
| `sage/utils/trainer.py` | shared Trainer (AdamW, clip, plateau LR, early stop, best/last ckpt, resume) |
| `experiments/train.py` | train any model on ETT |
| `experiments/synthetic_experiment.py` | synthetic spike experiment, tables and figures |

## Running

```bash
# ETT (all scripts take --device {auto,cpu,cuda})
python experiments/train.py --config configs/tiny.yaml --dataset ETTh1 --model mamba            # < 1 min on CPU
python experiments/train.py --config configs/default.yaml --dataset ETTh1 --model transformer --H 192 --seed 1
python experiments/train.py --config configs/default.yaml --dataset ETTm1 --model sage_ts --router wavelet_only
python experiments/train.py ... --resume     # continue from <out>/last.pt

# synthetic spike experiment (parallel CPU workers; finished runs are skipped on rerun)
python experiments/synthetic_experiment.py --workers 6 --threads 2
python experiments/synthetic_experiment.py --plot-only

# figures
python scripts/make_burstiness_demo.py
python scripts/make_synthetic_examples.py
```

## Notes

- The wavelet per-level scale is the median of |d_j| over the whole input window, so the
  detail coefficients are strictly causal but the normalised score uses a window-level scale.
  The window is always the lookback, so no horizon value reaches it.
- With Gaussian noise the per-patch score (max of 16 steps) sits around 3 on calm data, so a
  score of 3 is not a spike threshold; spikes typically score 10+.
- mambapy runs the selective scan in pure PyTorch; on CPU it dominates run time. Two torch
  threads per process is about as fast as ten, so parallel processes give better throughput.
- Parameter counts at the default config (L=96, H=96, d_model=128, 2 layers): mamba_only
  504,672; transformer_only 403,808; SAGE-TS 900,964-909,350 (routers within 1% of each other).
  SAGE-TS carries both experts plus two cross-attention blocks per layer, so it has ~1.8-2.2x
  the parameters of a single-expert baseline.

# Handoff: state of SAGE-TS as of 2026-12-05

Read this first, then `CLAUDE.md` (rules and scope) and `docs/results.md` (all numbers so far).

## 1. What the project is

SAGE-TS is a time series forecaster that routes each 16-step input patch either to a Mamba expert
(calm segments) or to a Transformer expert (bursty segments). The routing signal is a causal Haar
wavelet burstiness score computed from the input. The two experts exchange information through
cross-attention in every layer. The same score doubles as a label-free anomaly alarm.
Product framing (use cases, pitch, viva questions): `docs/product.md`.

## 2. Where everything stands

| Area | State | Where |
|---|---|---|
| Code, tests | complete; **154 tests pass** (`.venv\Scripts\python -m pytest -q`, about 3 to 6 min on CPU) | `sage/`, `experiments/`, `tests/` |
| Datasets | ETTh1/2, ETTm1/2, weather, exchange_rate, national_illness downloaded; electricity/traffic need `--include-large`; NAB in `data/raw/nab/` | `sage/data/ett.py` registry, `scripts/download_data.py --all` |
| Synthetic spike experiment | **done**, 30 runs, 3 seeds | `results/synthetic_results.csv`, `docs/results.md` section 4 |
| Real-data grid, seed 0 (`configs/cpu_full.yaml`, 21 runs, d_model 64) | **done on Colab T4** | local copy in `results/colab/cpu_full/` (from the user's zip; git-ignored); `docs/results.md` sections 1 to 3 |
| Burst-stratified evaluation and router diagnostics | **done** for seed 0 | `experiments/burst_analysis.py`; `results/colab/cpu_full/analysis/` |
| NAB anomaly benchmark | **done** | `experiments/anomaly_benchmark.py`; `results/anomaly/`; `docs/results.md` section 5 |
| Demo app | assets re-exported from the real ETTh1 checkpoints (wavelet-only router) | `app/`; run `.venv\Scripts\python -m streamlit run app/streamlit_app.py` |
| Seeds 1 and 2 (`configs/cpu_full_seeds12.yaml`, 42 runs) | **running on Colab when this was written** (user started it) | will land in `MyDrive/sagets_results/cpu_full/` |
| Router fixes `wavelet_calibrated`, `wavelet_prior` | **implemented and tested, NOT trained yet** | `sage/models/sage_ts.py`, `configs/router_fix.yaml` |
| Full-size grids (`midsem.yaml` 43 runs, `extended.yaml` 120 runs) | not run | Colab notebook |

## 3. Key findings so far (honest)

1. With seed 0 and the small model, SAGE-TS is competitive but **not reliably better** than
   Transformer-only (gaps of 0.001 to 0.003 MSE). DLinear wins on Exchange-rate.
2. The free **learned router routes backwards**: correlation(burstiness, gate) is −0.08 to −0.42, and on
   ETTh1 it collapses to about 1% Transformer. The same behaviour appears in the synthetic experiment.
3. The **wavelet-only router routes by burstiness** (corr +0.85 to +0.98) but is miscalibrated: its
   centre log(1+3) = 1.39 comes from synthetic data, the real train medians are 1.62 to 1.78, so it sends
   76 to 96% of patches to the Transformer. This motivated the two router fixes.
4. The **burstiness score is a good anomaly alarm**: on NAB it has the best event F1 (0.283) and about
   30% fewer false alarms than a rolling z-score at the 99.5 threshold.

## 4. Rules that matter for the next session

- **All training runs on Google Colab, never on the local laptop** (user's instruction: the laptop
  needs about 6 hours for 21 small runs; a T4 needs well under one). Local CPU is fine for inference,
  analysis, tests and figures.
- `CLAUDE.md` hard rules still apply: no leakage, train-only scalers, normalised-scale metrics, seeded
  runs, mambapy only, tests for every module, ask before any design change.
- Do not quote published baseline numbers unless they are verified from the paper. An earlier
  unverified "DLinear paper 0.386" claim was retracted.
- Commits are local. The user pushes to GitHub (`origin`, `aarushitandon0/sage-ts`) themselves;
  Colab clones from there, so **new code must be pushed before a Colab run can use it**.

## 5. Exact next steps

### Step 1: collect the seeds 1 and 2 run (already running on Colab)
When it finishes, the user downloads `MyDrive/sagets_results/cpu_full/` as a zip (with `ckpt/`).
Then, locally:

```powershell
# unzip into a fresh folder, replacing the seed-0-only copy
Remove-Item -Recurse -Force results\colab\cpu_full
Expand-Archive <zip> -DestinationPath results\colab
.venv\Scripts\python experiments/make_tables.py --csv results/colab/cpu_full/results.csv
.venv\Scripts\python experiments/burst_analysis.py --results-dir results/colab/cpu_full --device cpu
```

Update `docs/results.md` sections 1 to 3 with mean ± std over 3 seeds. Key question: is any SAGE-TS
gap larger than its standard deviation?

### Step 2: train the router fixes on Colab
1. The user pushes this commit (`git push origin main`).
2. After step 1's Colab run has finished (two sessions must never append to the same results.csv),
   in the Colab notebook cell 4: `CONFIG = 'router_fix'`, `RESULTS_NAME = 'cpu_full'`, then Run all.
   18 runs (3 datasets × 2 routers × 3 seeds); the notebook's cell 4 prints the time estimate.
3. Download the zip and repeat the local commands of step 1.

What to look for in `analysis/burst_analysis.md`:
- `wavelet_calibrated`: Transformer share should be about 0.5 and corr strongly positive. Does its MSE
  beat `wavelet_only` and the `random` control (same size)?
- `wavelet_prior`: does corr stay positive after training (no collapse)? If it still collapses or
  inverts, the next fix is a load-balancing loss in place of the entropy term. That is a design
  change, so ask the user first.

### Step 3 (if GPU time allows): full-size grid
`CONFIG = 'midsem'` (43 runs, d_model 128, ETTh1/ETTm1, H 96 and 192, 2 seeds). Consider adding
`wavelet_calibrated` / `wavelet_prior` to its `routers` list if step 2 shows they help. Changing an
existing config's grid is fine, but say so in the results.

### Step 4: write-up
- Fill in verified literature numbers (PatchTST, iTransformer, DLinear at L = 96) in
  `docs/results.md` section 1, with citations.
- Regenerate figures from the best checkpoints (`experiments/make_figures.py`, see the README section
  "Figures from trained checkpoints") and copy them to `docs/figs/`.
- If a new router clearly works, re-export the demo assets with it
  (`scripts/export_demo_assets.py --sage-ckpt <ETTh1 run>`) and retake the app screenshots in `ss/`.
- Update `docs/product.md` section 6 (viva answers) with the final numbers.

## 6. File map of what was added in the 2026-12-05 sessions

| File | Purpose |
|---|---|
| `sage/data/ett.py` | dataset registry and standard splits for all forecasting datasets |
| `sage/data/nab.py`, `sage/utils/anomaly.py`, `experiments/anomaly_benchmark.py` | NAB anomaly benchmark |
| `sage/models/dlinear.py` | DLinear baseline |
| `sage/models/sage_ts.py` | + `wavelet_calibrated`, `wavelet_prior` routers, `calibrate_router` |
| `sage/models/factory.py` | + `calibrate_model` (called by `run_grid.py` and `train.py` before training) |
| `experiments/burst_analysis.py` | burst-stratified error and router diagnostics for a finished grid |
| `configs/cpu_full.yaml`, `cpu_full_seeds12.yaml`, `router_fix.yaml`, `extended.yaml` | grids |
| `notebooks/colab_sage_ts.ipynb`, `scripts/colab_run.sh` | Colab training (results on Google Drive) |
| `scripts/run_cpu_grid.sh` | local CPU sharded grid (kept for completeness; do not use per the user's rule) |
| `docs/results.md`, `docs/product.md`, `docs/figs/` | results write-up, product framing, figures |
| `tests/test_datasets.py`, `test_dlinear.py`, `test_anomaly.py`, `test_burst_analysis.py`, `test_router_fixes.py` | new tests |

Local-only (git-ignored) data the next session can use directly: `results/colab/cpu_full/` (21 seed-0
checkpoints and analysis), `results/synthetic_runs/`, `results/anomaly/`, and the user's two zips in the
repo root (`*.zip`, ignored).

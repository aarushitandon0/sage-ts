# Handoff: state of SAGE-TS as of 2026-12-05 (second session)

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
| Code, tests | complete; **161 tests pass** (`.venv\Scripts\python -m pytest -q`, about 3 min on CPU) | `sage/`, `experiments/`, `scripts/`, `tests/` |
| Datasets | ETTh1/2, ETTm1/2, weather, exchange_rate, national_illness downloaded; electricity/traffic need `--include-large`; NAB in `data/raw/nab/` | `sage/data/ett.py`, `scripts/download_data.py --all` |
| Synthetic spike experiment | **done**, 30 runs, 3 seeds | `docs/results.md` section 4 |
| Small real-data grid, seeds 0 to 2 (`cpu_full` + `cpu_full_seeds12`, 63 runs) | **done on Colab T4** | `docs/results.md` section 1 |
| Router fixes `wavelet_calibrated`, `wavelet_prior` (`router_fix`, 18 runs) | **done on Colab T4** | `docs/results.md` sections 1 and 3 |
| All 81 small-grid runs combined | **done** with `scripts/merge_grids.py` | local: `results/colab/cpu_full_all/` (git-ignored): results.csv, tables, ckpt/, analysis/, figs_learned/, figs_wavelet_calibrated/ |
| Burst-stratified evaluation, router diagnostics | **done**, 3 seeds, all 9 models | `results/colab/cpu_full_all/analysis/`; `docs/results.md` sections 2 and 3 |
| NAB anomaly benchmark | **done** | `results/anomaly/`; `docs/results.md` section 5 |
| Literature numbers | **verified** for ETTh1/ETTh2 (iTransformer paper, Table 10); Exchange not verified, not quoted | `docs/results.md` section 1 |
| Figures in `docs/figs/` | regenerated from the 3-seed grid (ablation bar with all 9 models, burst plot, learned and calibrated heatmaps) | `docs/figs/` |
| Demo app | assets from the seed-0 ETTh1 wavelet-only checkpoint (unchanged) | `app/` |
| Full-size grids `midsem` (43 runs) + `midsem_routers` (24 runs) | **not run**: the next Colab step | `configs/midsem.yaml`, `configs/midsem_routers.yaml` |

## 3. Key findings (3 seeds, small model, honest)

1. **No SAGE-TS router beats Transformer-only by more than seed noise** on ETTh1, ETTh2 or Exchange.
   Paired by seed, every favourable gap is smaller than its standard deviation. On ETTh2 most routers are
   worse than Transformer-only. DLinear has the best Exchange MSE.
2. The free **learned router routes backwards** (negative corr in 11 of 12 seed and layer cases on ETTh)
   and collapses onto Mamba on ETTh1.
3. **`wavelet_calibrated` works as intended mechanically**: Transformer share 0.45 (ETTh1) and 0.49 (ETTh2),
   corr +0.92 to +0.99. On Exchange it is 0.82, because the test period is burstier than train.
4. **`wavelet_prior` does not collapse or invert** (corr at least +0.50 in every seed and layer), so the
   handoff's fallback (a load-balancing loss) is not needed. No accuracy gain either.
5. The only consistent routing effect: on ETTh1's 72 bursty test windows the pure wavelet routers
   (0.320) beat Transformer-only (0.365), learned (0.356) and random (0.341). DLinear and Mamba-only are as
   good there.
6. The burstiness score is a good anomaly alarm (NAB: best event F1, about 30% fewer false alarms than a
   rolling z-score).

## 4. Things fixed in this session

- `experiments/make_figures.py`: `NAMES` lacked `dlinear` and the two new routers, so `forecast_examples`
  crashed for them and **`ablation_bar` silently left them out**. Fixed; regression test added.
- `notebooks/colab_sage_ts.ipynb` cell 7: it hardcoded the seed-0 learned/mamba/transformer checkpoints.
  In grids without them (seeds12, router_fix), `make_figures` failed and the cell **copied stale figures
  from an earlier run** into the results folder. All `figs/` folders in the seeds12 and router_fix zips
  are therefore copies of the cpu_full figures, so do not use them. The cell now skips cleanly.
- The Colab runs wrote to separate Drive folders (not into `cpu_full` as the configs suggested).
  `scripts/merge_grids.py` combines folders safely: it refuses duplicate run ids, missing checkpoints and
  model-size mismatches. The notebook now says "one folder per grid, merge locally".
- `experiments/burst_analysis.py`: readable x labels with 9 models.

## 5. Rules that matter for the next session

- **All training runs on Google Colab, never on the local laptop.** Local CPU is fine for inference,
  analysis, tests and figures (the 81-run burst analysis took about 16 min on a 12-core CPU).
- `CLAUDE.md` hard rules still apply: no leakage, train-only scalers, normalised-scale metrics, seeded
  runs, mambapy only, tests for every module, ask before any design change.
- Quote published numbers only if verified from the paper text (see section 1 of results.md for the
  ones that are).
- Commits are local. The user pushes to GitHub (`origin`); Colab clones from there, so **new code must
  be pushed before a Colab run can use it**.

## 6. Exact next steps

### Step 1: full-size grid on Colab (user)
1. `git push origin main` (this session's commits, which include `configs/midsem_routers.yaml` and the
   notebook fix).
2. Colab notebook: `Runtime -> Change runtime type -> T4 GPU`. Cell 4: `CONFIG = 'midsem'` (the default
   now), `RESULTS_NAME = CONFIG`. `Run all`. Cell 4 prints the time estimate (an upper bound). If the
   session disconnects, rerun all cells: finished runs are skipped and the interrupted one resumes.
3. In a later session (never two sessions on the same folder at once): `CONFIG = 'midsem_routers'`, Run all.
4. Download both Drive folders `MyDrive/sagets_results/midsem/` and `.../midsem_routers/` as zips (with
   `ckpt/`) into the repo root.

### Step 2: local analysis (Claude)
```powershell
Expand-Archive <midsem zip> -DestinationPath results\colab
Expand-Archive <midsem_routers zip> -DestinationPath results\colab
.venv\Scripts\python scripts/merge_grids.py --out results/colab/midsem_all results/colab/midsem results/colab/midsem_routers
.venv\Scripts\python experiments/make_tables.py --csv results/colab/midsem_all/results.csv
.venv\Scripts\python experiments/burst_analysis.py --results-dir results/colab/midsem_all --device cpu
$C = "results/colab/midsem_all/ckpt"
.venv\Scripts\python experiments/make_figures.py --sage-ckpt $C/ETTh1_sage_learned_L96_H96_s0 `
  --sage-ckpt-ettm1 $C/ETTm1_sage_learned_L96_H96_s0 --mamba-ckpt $C/ETTh1_mamba_only_L96_H96_s0 `
  --transformer-ckpt $C/ETTh1_transformer_only_L96_H96_s0 --results-csv results/colab/midsem_all/results.csv `
  --out-dir results/colab/midsem_all/figs --device cpu
```
Then add a "full-size grid" section to `docs/results.md` (ETTh1/ETTm1, H 96 and 192, mean ± std over
2 seeds, paired gaps against Transformer-only, router diagnostics), and update README status,
`docs/product.md` section 6 and this file.

### Step 3 (optional)
- Re-export the demo assets with the `wavelet_calibrated` router (it routes about 50/50, which shows the
  mechanism better than wavelet-only's 83% Transformer):
  `scripts/export_demo_assets.py --sage-ckpt results/colab/cpu_full_all/ckpt/ETTh1_sage_wavelet_calibrated_L96_H96_s0`,
  then retake the screenshots in `ss/`. Not done yet, because it changes what the demo shows.
- A genuinely bursty forecasting benchmark (results.md section 6, item 5). This is new scope, so ask first.

## 7. Local-only data (git-ignored)

`results/colab/cpu_full/` (seed 0), `results/colab/cpu_full_seeds12/`, `results/colab/router_fix/` (the
extracted Colab zips) and `results/colab/cpu_full_all/` (the merged grid, tables, analysis and figures),
`results/synthetic_runs/`, `results/anomaly/`, and the user's zips in the repo root.

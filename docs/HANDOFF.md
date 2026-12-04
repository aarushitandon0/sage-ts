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
| Code, tests | complete; **194 tests pass** (`.venv\Scripts\python -m pytest -q`, about 3 min on CPU) | `sage/`, `experiments/`, `scripts/`, `tests/` |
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
| **Upgrade experiment** (approved 2026-12-05): protocol sweep + upgraded SAGE-TS (linear skip, parameter-matched, load-balanced router) | **implemented and tested, NOT trained yet**: the next Colab step | `notebooks/colab_upgrade.ipynb`, `configs/protocol_*.yaml`, `configs/final_small.yaml`, `experiments/select_by_val.py` |
| Full-size grids `midsem` (43 runs) + `midsem_routers` (24 runs) | not run; do this AFTER the upgrade experiment (with its protocol and, if it helps, its SAGE-TS variant) | `configs/midsem.yaml`, `configs/midsem_routers.yaml` |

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

7. **Why the models could not be separated:** with lr 5e-4 / dropout 0.1 the deep models peak on validation
   within the first epochs (mean best epoch 0.0 to 1.7 on ETTh, up to 3.3 on Exchange) and then overfit, so
   the grid mostly measured "best after one epoch". This motivated the upgrade experiment.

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

The user asked for SAGE-TS to beat every model. It was agreed (2026-12-05) that this cannot be
guaranteed or forced (no test-set tuning, no extra budget for SAGE-TS only, no best-seed reporting). The
approved route is the upgrade experiment below, reported honestly whatever it shows.

### Step 1: upgrade experiment on Colab (user)
1. `git push origin main` (Colab clones from GitHub).
2. Open `notebooks/colab_upgrade.ipynb` in Colab (File -> Open notebook -> GitHub), `Runtime -> Change
   runtime type -> T4 GPU`, `Runtime -> Run all`. Stage A (48 runs, small) then the automatic protocol
   selection, then stage B (156 runs; cell 6 prints an upper-bound time estimate first). After a
   disconnect: Run all again (finished runs are skipped, the interrupted one resumes).
3. Download `MyDrive/sagets_results/upgrade/` as a zip (with checkpoints if possible) into the repo root.

### Step 2: local analysis (Claude)
```powershell
Expand-Archive <upgrade zip> -DestinationPath results\colab
Get-Content results/colab/upgrade/protocol/selected_protocol.json
.venv\Scripts\python experiments/select_by_val.py variant --csv results/colab/upgrade/final_small/results.csv `
  --dev ETTh1,ETTh2,exchange_rate --out results/colab/upgrade/final_small/selected_variant.json `
  --summary results/colab/upgrade/final_small/final_summary.md
.venv\Scripts\python experiments/make_tables.py --csv results/colab/upgrade/final_small/results.csv
.venv\Scripts\python experiments/burst_analysis.py --results-dir results/colab/upgrade/final_small --device cpu
```
Then write a new section in `docs/results.md` from `final_summary.md`: the selected protocol and its
validation scores, the selected SAGE-TS variant, the dev and held-out (ETTm1) comparison with paired Δ,
and the ablations (`transformer_only_lin` vs SAGE-TS + linear: is the gain only the linear path?
`_pm` vs full size: is it only size? `random` control: is it routing?). Report losses as losses.

### Step 3: full-size grid
Only after step 2. Run `midsem` (and `midsem_routers`) with the selected protocol: pass
`--protocol <selected_protocol.json>` (add it to the notebook cell 5 command), and, if the upgraded
SAGE-TS helped on ETTm1, add its tagged variant to `configs/midsem_routers.yaml` (`models: [sage_ts+lin]`).

### Step 4 (optional)
- Re-export the demo assets with the best SAGE-TS checkpoint and retake the screenshots in `ss/`.
- A genuinely bursty forecasting benchmark (results.md section 6, item 5). This is new scope, so ask first.

## 7. Local-only data (git-ignored)

`results/colab/cpu_full/` (seed 0), `results/colab/cpu_full_seeds12/`, `results/colab/router_fix/` (the
extracted Colab zips) and `results/colab/cpu_full_all/` (the merged grid, tables, analysis and figures),
`results/synthetic_runs/`, `results/anomaly/`, and the user's zips in the repo root.

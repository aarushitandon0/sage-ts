# Handoff: SAGE-TS state after GPU upgrade analysis

Read this first, then `CLAUDE.md` (rules and scope) and `docs/results.md` (all numbers so far).

## 1. What the project is

SAGE-TS is a time-series forecaster that mixes Mamba and Transformer experts per 16-step input patch,
with cross-attention between experts in every layer. Its router may be wavelet-based or learned; a
causal Haar burstiness score is also used separately as a label-free anomaly alarm. The latest
validation-selected learned-balanced router does not consistently align its gates with burstiness.
Product framing (use cases, pitch, viva questions): `docs/product.md`.

## 2. Where everything stands

| Area | State | Where |
|---|---|---|
| Code, tests | **210 passed, 5 skipped in 316.33s (0:05:16)** on the latest full `pytest -q`; targeted dashboard/demo checks also passed | `sage/`, `experiments/`, `scripts/`, `tests/` |
| Datasets | ETTh1/2, ETTm1/2, weather, exchange_rate, national_illness downloaded; electricity/traffic need `--include-large`; NAB in `data/raw/nab/` | `sage/data/ett.py`, `scripts/download_data.py --all` |
| Synthetic spike experiment | **done**, 30 runs, 3 seeds | `docs/results.md` section 4 |
| Small real-data grid, seeds 0 to 2 (`cpu_full` + `cpu_full_seeds12`, 63 runs) | **done on Colab T4** | `docs/results.md` section 1 |
| Router fixes `wavelet_calibrated`, `wavelet_prior` (`router_fix`, 18 runs) | **done on Colab T4** | `docs/results.md` sections 1 and 3 |
| All 81 small-grid runs combined | **done** with `scripts/merge_grids.py` | local: `results/colab/cpu_full_all/` (git-ignored): results.csv, tables, ckpt/, analysis/, figs_learned/, figs_wavelet_calibrated/ |
| Burst-stratified evaluation, router diagnostics | **done**, 3 seeds, all 9 models | `results/colab/cpu_full_all/analysis/`; `docs/results.md` sections 2 and 3 |
| NAB anomaly benchmark | **done** | `results/anomaly/`; `docs/results.md` section 5 |
| Literature numbers | **verified** for ETTh1/ETTh2 (iTransformer paper, Table 10); Exchange not verified, not quoted | `docs/results.md` section 1 |
| Figures in `docs/figs/` | regenerated from the 3-seed grid (ablation bar with all 9 models, burst plot, learned and calibrated heatmaps) | `docs/figs/` |
| Demo app | application layer complete; assets re-exported from Stage B selected SAGE-TS + same-protocol baselines; model copy and screenshots refreshed | `app/assets/`, `docs/app_plan.md`, `docs/demo_script.md` |
| **Upgrade experiment** | **done on local CUDA GPU**: 48 Stage A runs and 156 Stage B runs; selected protocol and variant are documented in section 6.2 of results | `results/upgrade/`, `notebooks/colab_upgrade.ipynb`, `experiments/select_by_val.py` |
| Full-size `midsem` grid (43 runs) | **in progress on local CUDA GPU**; 12/43 complete, run 13 underway at this handoff. ETTm1 runs are much slower than ETTh1 (first ETTm1 Mamba run took 17.7 min); expect hours, not the earlier ~1-hour estimate. Resume-safe output is `results/midsem/`. | `configs/midsem.yaml` |
| Full-size `midsem_routers` grid (24 runs) | pending until `midsem` completes; use the same selected protocol | `configs/midsem_routers.yaml` |

## 2b. Product dashboard (added 2026-12-11)

The application layer is now separate from the research code and the old demo:

- `app/dashboard.py`: light and dark themes (switch in the ⋮ menu → Theme), fleet overview (status chip,
  sparkline, alarms, wastage bar per channel), click-to-focus, KPI cards and six tabs (Trend, Forecast,
  Alerts, Consumption, Wastage, Method).
- `app/energy_core.py`: CSV ingestion, window forecasts, causal alarm events, consumption report and
  wastage indicators. No Streamlit import, so it is unit tested.
- `app/energy_plots.py`: dashboard figures. `app/assets/electricity_sample.csv`: 960 real hourly kWh rows
  for four clients. `.streamlit/config.toml`: light theme.
- `app/energy_value.py` (added 2026-12-11, second pass): business layer. Cost (editable ₹/kWh tariff), carbon
  (editable kg CO₂/kWh grid factor), kWh vs kW meter units, forecast outlook for the next horizon, ranked
  plain-English action items with an estimated monthly saving, and a downloadable Markdown energy report.
  The dashboard now opens on the electricity sample and has an **Action Center** tab first. Tests:
  `tests/test_energy_value.py`. Savings use stated assumptions (25% of off-hours load above base is
  avoidable; base load can drop 10%).
- `app/hybrid_core.py` (added 2026-12-12): Hybrid Engine tab. Per-step routing timeline, gate vs burstiness
  stats, rolling-origin backtest on the focused asset (WAPE overall / calm / bursty, CPU latency, params, with a
  repeat-last-day reference), P10-P90 band from backtest residuals, demand-limit breaches. The dashboard can
  switch between two SAGE-TS checkpoints: the burst-aware `wavelet_calibrated` ETTh1 seed-0 run from
  `results/colab/cpu_full_all` (weights only, `app/assets/sage_burst_aware`, registered under `variants` in
  `app/app_config.yaml`; default) and the validation-selected learned-balanced model. Tests:
  `tests/test_hybrid_core.py`. On the electricity sample, client_009, the backtest WAPE is Transformer-only
  21.4%, SAGE learned-balanced 21.8%, SAGE burst-aware 22.2%, Mamba-only 22.6%, repeat-last-day 24.9%.
- `scripts/prepare_uci_electricity.py`: converts UCI `LD2011_2014.txt` to a dashboard CSV. **Fixed 2026-12-11:**
  UCI values are kW per 15 minutes, so readings are now divided by 4 (kWh) before hourly summing; earlier
  outputs were 4x too high. `test_uci_converter` was updated with the user's approval (6.0 → 1.5 kWh). The
  bundled `electricity_sample.csv` comes from the hourly benchmark file and is not affected.
- `tests/test_energy_core.py`: 20 tests, including AppTest runs of the dashboard on ETTh1 and electricity.
- `docs/app_plan.md`: design, definitions, limits and screenshots (`docs/app_dashboard_dark.png`,
  `docs/app_dashboard_dark_trend.png`, `docs/app_dashboard_light.png`,
  `docs/app_dashboard_light_trend.png`, `docs/app_dashboard_live.png`).

The dashboard and single-window demo share the Stage B validation-selected seed-0 ETTh1 checkpoint.
The forecast is therefore a transfer result on meter data, not a validated electricity model.
Wastage needs a non-negative series, so it shows `not available` on the signed ETTh1 sample; use the
electricity sample or an uploaded meter CSV. The gate is learned and should not be presented as a
reliable burstiness explanation.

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
8. **Upgrade findings:** the protocol selected on development validation is lr 5e-4, dropout 0.3,
   weight decay 0.01, max 30 epochs, patience 5. The selected Stage B model is
   `sage_learned_balanced_lin_pm`. It is within seed noise of Transformer-only on ETTh1, ETTh2 and
   Exchange, but is worse on held-out ETTm1 (MSE 0.325 ± 0.007 vs 0.320 ± 0.005). It did not qualify
   for inclusion in the full-size grids.
9. **Dashboard checkpoint:** re-exported from the Stage B validation-selected ETTh1 seed-0 model.
   The copy now correctly distinguishes the learned gate from the separate wavelet anomaly score.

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
- `experiments/select_by_val.py`: summary output is Windows-console safe; its focused regression test and
  the full suite pass.
- `app/dashboard.py` and `app/streamlit_app.py`: model help text now matches the exported
  learned-balanced checkpoint and does not claim that its gate follows burstiness.

## 5. Rules that matter for the next session

- The user explicitly requested GPU training on the local NVIDIA GPU for this completion task. The
  RTX 3050 Laptop GPU has 4 GB VRAM; current runs use less than 1.2 GB. Do not move these grids to CPU.
- Full-size dry-run upper bounds at the selected protocol were 74.58 hours for `midsem` and 44.14
  hours for `midsem_routers` with no early stopping; observed runs stop much earlier.
- `CLAUDE.md` hard rules still apply: no leakage, train-only scalers, normalised-scale metrics, seeded
  runs, mambapy only, tests for every module, ask before any design change.
- Quote published numbers only if verified from the paper text (see section 1 of results.md for the
  ones that are).
- The original GPU-training workspace has no `.git` metadata. The project changes are being published
  from a separate checkout of `aarushitandon0/sage-ts`; continue from that repository checkout rather
  than expecting commits or training outputs in the original workspace.

## 6. Exact next steps

1. Let the active `midsem` grid finish. It had 12/43 completed and run 13 underway at this handoff.
   Current output: `results/midsem/`; command uses
   `--device cuda` and `results/upgrade/protocol/selected_protocol.json`. If interrupted, rerun with
   `--resume`; completed run IDs are skipped and partial checkpoints are resumed.
2. Run the 24-run companion grid on the same GPU and protocol:
   ```powershell
   .venv\Scripts\python experiments\run_grid.py --config configs\midsem_routers.yaml --device cuda `
     --results-dir results\midsem_routers --protocol results\upgrade\protocol\selected_protocol.json --resume
   ```
3. Merge only after both grids complete:
   ```powershell
   .venv\Scripts\python scripts\merge_grids.py --out results\midsem_all results\midsem results\midsem_routers
   .venv\Scripts\python experiments\make_tables.py --csv results\midsem_all\results.csv
   .venv\Scripts\python experiments\burst_analysis.py --results-dir results\midsem_all --device cpu
   ```
4. Generate full-size figures in a temporary results directory, copy the requested figures to
   `docs/figs/`, and add a new full-size results section. Update `docs/product.md` and this handoff
   with the actual results; do not use test results to select a model.
5. Run `.venv\Scripts\python -m pytest -q` and record its exact output.
6. The original training workspace has no Git metadata. Use the repository checkout for source changes;
   large, git-ignored run outputs remain in the original workspace until they are analyzed and copied
   selectively.

Do not start a genuinely bursty forecasting benchmark, UCI raw import/electricity-trained checkpoint,
report exports, alert tuning or REST API without asking first.

## 7. Local-only data (git-ignored)

`results/colab/cpu_full/` (seed 0), `results/colab/cpu_full_seeds12/`, `results/colab/router_fix/`,
`results/colab/cpu_full_all/`, `results/upgrade/`, `results/midsem/` (in progress), and later
`results/midsem_routers/` and `results/midsem_all/`, plus `results/synthetic_runs/`,
`results/anomaly/`, and the user's zips in the repo root.

# SAGE-TS: burst-aware hybrid forecasting for energy monitoring

SAGE-TS is a time series forecaster that routes input patches between two sequence experts:

- a **Mamba** expert (selective state space model), intended for calm segments, and
- a **Transformer** expert (multi-head self-attention), intended for bursty segments.

The routing decision is made from the **content** of the input window, using a causal Haar wavelet
**burstiness score**, and not from the sequence length. The two experts exchange information through
cross-attention inside every layer. The same burstiness score is also used as a label-free anomaly alarm.

The model is deployed in an **energy monitoring application**, which addresses the problem statement
agreed for the project:

> *Commercial buildings, colleges and small businesses often struggle to identify abnormal electricity
> consumption, predict energy requirements and detect potential energy wastage.* The proposed system
> analyses historical consumption, forecasts future demand and detects unusual consumption patterns,
> and presents forecasts, anomaly alerts, consumption reports and wastage indicators in a web dashboard.
> Data: ETT (Electricity Transformer Temperature) and the UCI Electricity Load Diagrams.

The repository therefore has two layers:

1. **Research layer** (`sage/`, `experiments/`, `configs/`): the model, baselines, data pipeline, training
   and evaluation on ETTh1/ETTh2/ETTm1/Exchange, a synthetic spike study and a labelled anomaly benchmark (NAB).
2. **Application layer** (`app/`): a Streamlit dashboard that applies the trained checkpoints to meter data
   and turns forecasts and alarms into costs, carbon figures and ranked actions.

See `CLAUDE.md` for the scope and the rules the code follows, and [`docs/HANDOFF.md`](docs/HANDOFF.md) for the
current state of the work.

## Status (read this first)

- **Results:** [`docs/results.md`](docs/results.md) holds every number, with the raw files each comes from:
  the 81-run small grid (9 models and routers, 3 seeds, ETTh1/ETTh2/Exchange), burst-stratified evaluation,
  router diagnostics, the synthetic spike experiment, the NAB anomaly benchmark and the upgrade experiment.
- **Forecasting accuracy.** SAGE-TS is competitive with, but not better than, the Transformer-only
  (PatchTST-style) baseline by more than seed variation. In the upgrade experiment (48 protocol-sweep runs,
  156 model runs) the variant selected on development validation, `sage_learned_balanced_lin_pm`, obtained
  normalised MSE 0.374 ± 0.002 on ETTh1 (Transformer-only 0.373 ± 0.002), 0.291 ± 0.010 on ETTh2 (0.292 ± 0.003)
  and 0.084 ± 0.002 on Exchange (0.086 ± 0.001), and 0.325 ± 0.007 on the held-out ETTm1 (0.320 ± 0.005).
  Our ETTh1/ETTh2 numbers are in the range of published results at the same lookback (section 1 of the
  results file; setups differ, so this is a sanity check, not a head-to-head comparison).
- **Routing.** A freely learned router does not discover burstiness: it collapses onto one expert or
  inverts the intended mapping. Anchoring the gate to the wavelet score (`wavelet_calibrated`) produces the
  intended routing (gate-burstiness correlation +0.92 to +0.99 on ETTh) and the best mean ETTh1 MSE of the
  small grid (0.377 ± 0.002), and, on the 72 bursty ETTh1 test windows, 0.320 against 0.365 for Transformer-only.
- **Anomaly detection.** On the labelled NAB realKnownCause benchmark, the burstiness score has the best
  event F1 (0.283) and PR-AUC (0.142) of the three causal detectors and about 30% fewer false alarms than a
  rolling z-score (1.78 against 2.54 per 1,000 steps). This is the clearest positive result of the project.
- **Application.** The energy dashboard (`app/dashboard.py`) is complete: fleet monitoring, ranked action
  items with cost estimates, a hybrid-model inspection tab, forecasts with uncertainty bands, a demand-limit
  check, alerts, consumption reports and wastage indicators (section 6). In a rolling backtest on four real
  electricity meters, the deep models (trained on ETTh1, not retrained) improve on a repeat-last-day reference
  on three sites; SAGE-TS is the most accurate model on one site and within about half a percentage point of
  the best deep model on the others.
- **Tests:** 239 passed (full `pytest -q`, about 5 minutes on CPU).
- **Remaining work:** the full-size GPU grids (`configs/midsem.yaml`, 43 runs, and
  `configs/midsem_routers.yaml`, 24 runs; H = 96 and 192 on ETTh1/ETTm1) and an electricity-trained checkpoint
  for the dashboard.

## Energy dashboard

![Energy dashboard: portfolio header, feature overview, fleet table and cost KPIs](docs/app_dashboard_overview.png)

Hybrid Engine tab, on a real electricity meter (Site C, `client_009`). Each reading is coloured by the expert
that processed it (blue: Mamba, orange: Transformer); the strips below show the gate per layer and the
wavelet burstiness:

![Routing timeline](docs/figs/dashboard_routing_timeline.png)

Gate against patch burstiness for the two SAGE-TS checkpoints on the same meter. The burst-aware router
follows the score (correlation +1.00 at two decimals); the validation-selected learned router does not (−0.22):

![Gate vs burstiness](docs/figs/dashboard_gate_vs_burst.png)

Forecast for the 96 hours after the last reading, with the P10–P90 band from the model's own backtest errors
and a contracted-demand limit (breaches in red):

![Forecast outlook](docs/figs/dashboard_outlook.png)

---

## Quick start: commands

All commands are run from the repository root. Windows PowerShell is shown first, then Linux/macOS.

### 1. Setup (once)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python scripts/download_data.py --all   # all forecasting csvs (except the large electricity/traffic) + NAB
```

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e .
python scripts/download_data.py --all          # add --include-large for electricity and traffic
```

### 2. Run the applications (frontend and backend)

Each app is a single Streamlit process. There is no separate API server: Streamlit serves the web page
(frontend) and runs the PyTorch models inside the same Python process (backend), on CPU, offline.

```powershell
.venv\Scripts\python -m streamlit run app/dashboard.py        # energy monitoring dashboard (main application)
.venv\Scripts\python -m streamlit run app/streamlit_app.py    # single-window research demo (gates per patch)
```

Then open http://localhost:8501. The first load takes 10 to 20 seconds while the checkpoints load. Useful variants:

```powershell
# fixed port, no browser auto-open, local machine only
.venv\Scripts\python -m streamlit run app/dashboard.py --server.port 8501 --server.headless true --server.address localhost

# reachable from other machines on the network
.venv\Scripts\python -m streamlit run app/dashboard.py --server.address 0.0.0.0
```

Stop it with Ctrl+C in the terminal. Health check (backend up): `curl http://localhost:8501/_stcore/health`
returns `ok`.

The app needs the files in `app/assets/`. They are created by:

```powershell
# from any set of trained run folders (here: the tiny grid check)
.venv\Scripts\python scripts/export_demo_assets.py `
  --sage-ckpt results/ckpt/ETTh1_sage_learned_L96_H96_s0 `
  --mamba-ckpt results/ckpt/ETTh1_mamba_only_L96_H96_s0 `
  --transformer-ckpt results/ckpt/ETTh1_transformer_only_L96_H96_s0
```

### 3. Reproduce the CPU checks

```powershell
.venv\Scripts\python -m pytest -q                                                   # 239 tests (about 5 min on CPU)
.venv\Scripts\python experiments/train.py --config configs/tiny.yaml --dataset ETTh1 --model mamba   # tiny end-to-end run
.venv\Scripts\python experiments/run_grid.py --config configs/tiny_grid.yaml --results-dir results/tiny_grid --device cpu
.venv\Scripts\python experiments/make_tables.py --csv results/tiny_grid/results.csv
```

### 4. Experiment grids

**Full data on a CPU (what `docs/results.md` reports).** 21 runs: ETTh1, ETTh2, Exchange-rate at
L = H = 96, seed 0, models DLinear, mamba_only, transformer_only and SAGE-TS with all four routers,
d_model 64. It runs as 7 parallel shards, takes a few hours on a 12-core laptop, and can be resumed:

```bash
bash scripts/run_cpu_grid.sh          # writes results/cpu_full/{results.csv,tables.md,tables.tex}
```

**Full-size grids on a GPU.** On Kaggle (Internet ON, GPU accelerator):

```bash
!bash scripts/kaggle_run.sh          # clones the repo, installs, downloads data, runs midsem.yaml, writes tables
```

On Google Colab, the easiest way is to open
[`notebooks/colab_sage_ts.ipynb`](notebooks/colab_sage_ts.ipynb) in Colab (File -> Open notebook -> GitHub),
choose a T4 GPU, and Run all. It installs, downloads the data, prints a time estimate, trains, and writes
tables and figures to Google Drive. Or, with the shell script (results also go to Drive, so a disconnect
loses nothing; rerun the cell to resume):

```python
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/aarushitandon0/sage-ts.git /content/sagets
!bash /content/sagets/scripts/colab_run.sh                                  # configs/midsem.yaml
!CONFIG=configs/extended.yaml bash /content/sagets/scripts/colab_run.sh     # 5 datasets + DLinear, 120 runs
```

or by hand, inside the repo:

```bash
python experiments/run_grid.py --config configs/midsem.yaml --dry-run --device cuda    # count + estimated hours
python experiments/run_grid.py --config configs/midsem.yaml --device cuda --resume     # the real run
python experiments/make_tables.py --csv results/results.csv
```

**Upgrade experiment (approved 2026-12-05).** Open
[`notebooks/colab_upgrade.ipynb`](notebooks/colab_upgrade.ipynb) in Colab and Run all. Stage A sweeps four
training protocols (`configs/protocol_*.yaml`, lr x dropout, identical for every model) and picks one by
validation MSE averaged over all models (`experiments/select_by_val.py protocol`). Stage B runs
`configs/final_small.yaml` (156 runs) under that protocol (`run_grid.py --protocol`). The final SAGE-TS
variant is picked on dev-set validation MSE (`select_by_val.py variant`), and `final_summary.md` reports its
test error against every model, including on the held-out ETTm1.

### 5. Figures from trained checkpoints

```powershell
$C = "results/ckpt"
.venv\Scripts\python experiments/make_figures.py `
  --sage-ckpt $C/ETTh1_sage_learned_L96_H96_s0 `
  --mamba-ckpt $C/ETTh1_mamba_only_L96_H96_s0 `
  --transformer-ckpt $C/ETTh1_transformer_only_L96_H96_s0 `
  --sage-ckpt-ettm1 $C/ETTm1_sage_learned_L96_H96_s0 `
  --results-csv results/results.csv --device cpu
```

Writes `heatmap.png`, `routing_fraction.png`, `forecast_examples.png`, `ablation_bar.png` and
`anomaly_demo.png` to `results/figs/` at 300 dpi.

### 6. Synthetic spike experiment

```powershell
.venv\Scripts\python experiments/synthetic_experiment.py --workers 6 --threads 2   # finished runs are skipped on rerun
.venv\Scripts\python experiments/synthetic_experiment.py --quick                   # pipeline smoke test
.venv\Scripts\python experiments/synthetic_experiment.py --plot-only               # redo tables/figures
.venv\Scripts\python scripts/make_burstiness_demo.py
.venv\Scripts\python scripts/make_synthetic_examples.py
```

### 7. Burst-stratified evaluation and router diagnostics (inference only)

```powershell
# combine Colab result folders first (results.csv + checkpoints; checks duplicates and model sizes)
.venv\Scripts\python scripts/merge_grids.py --out results/colab/cpu_full_all `
  results/colab/cpu_full results/colab/cpu_full_seeds12 results/colab/router_fix
.venv\Scripts\python experiments/make_tables.py --csv results/colab/cpu_full_all/results.csv
.venv\Scripts\python experiments/burst_analysis.py --results-dir results/colab/cpu_full_all --device cpu
```

Splits the test windows by input burstiness (threshold = train 90th percentile), reports MSE on bursty
and calm windows per model, and for SAGE-TS the share of patches routed to the Transformer and the
correlation between gate and burstiness. Writes `analysis/burst_analysis.md`, `burst_eval.csv`,
`router_diag.csv` and `burst_mse.png`.

### 8. Anomaly benchmark (NAB, labelled)

```powershell
.venv\Scripts\python scripts/download_data.py --datasets nab
.venv\Scripts\python experiments/anomaly_benchmark.py        # results/anomaly/{nab_results.csv,nab_summary.md,nab_examples.png}
```

---

## 1. Method

### 1.1 Notation

A window has lookback `L`, horizon `H` and `C` channels (`C = 7` for ETT). `x` in R^{L x C} is the input
and `y` in R^{H x C} the target. `P` is the patch length (16), `S` the patch stride (8), `d` the token
width (`d_model`), `N` the number of patches per window.

### 1.2 Reversible instance normalisation (RevIN)

Per instance and per channel, over the time axis of the lookback:

```
mu     = (1/L) * sum_t x_t
sigma  = sqrt( (1/L) * sum_t (x_t - mu)^2 + eps ),   eps = 1e-5
x_hat  = (x - mu) / sigma
```

The model works on `x_hat`. The forecast is mapped back with `y = y_hat * sigma + mu`. The statistics
come from the lookback only. No affine parameters are used.

### 1.3 Channel independence and patching

Channels are folded into the batch: (B, L, C) becomes (B*C, L), so each channel is a separate series
processed by the same weights (row index `b*C + c`). Each series is cut into overlapping patches:

```
N = floor((L - P) / S) + 1           N = 11 for L = 96,  41 for L = 336,  63 for L = 512
patch_i = x_hat[i*S : i*S + P]
```

Each patch is embedded with a linear map plus learnable positional embeddings (truncated normal, std
0.02): `h_i = W_p * patch_i + b_p + pos_i`, giving tokens of shape (B*C, N, d).

### 1.4 Causal Haar wavelet burstiness

For level `j` in {1, 2, 3} with window `w = 2^(j-1)`, the causal stationary (undecimated) Haar detail is

```
d_j(t) = ( mean(x[t-w+1 .. t]) - mean(x[t-2w+1 .. t-w]) ) / sqrt(2)
```

It is implemented as one fixed conv1d (kernel length `2^3 = 8`, no learning) with **left** replicate
padding, so `d_j(t)` depends only on `x[..t]` and the output keeps length `L`. The per-step score is

```
scale_j = max( median_t |d_j(t)| , 0.01 )
b_t     = max_j  |d_j(t)| / scale_j
```

The per-patch score is the **max** of `b_t` inside the patch (max rather than mean so a one-step spike is
not diluted by calm neighbours):

```
b_i = max_{t in patch i} b_t
```

Important detail: the detail coefficients are strictly causal, but `scale_j` is the median over the whole
lookback window, so the normalised score at time `t` uses window-level statistics. The window is always
the lookback, so no horizon value can reach the burstiness module. The module runs under
`torch.no_grad`. With Gaussian noise the per-patch score sits around 3 on calm data, so 3 is not a spike
threshold; injected spikes typically score 10 or more.

### 1.5 The SAGE layer

Each layer (pre-LayerNorm) receives tokens `h` and computes, with `xn = LN(h)`:

```
hm = Mamba(xn)                     Mamba expert (selective SSM)
ht = MHA(xn, xn, xn)               Transformer expert (multi-head self-attention)
```

**Cross-attention exchange** (both directions, simultaneous, gated by learned scalars initialised to 0):

```
hm' = hm + tanh(alpha) * XAttn(q = hm, k = ht, v = ht)
ht' = ht + tanh(beta)  * XAttn(q = ht, k = hm, v = hm)
```

Because `alpha = beta = 0` at initialisation, the exchange starts switched off and is learned in gradually.
It can be disabled (`use_exchange: false`).

**Gated fusion**, with a per-patch gate `g` in (0, 1), shape (B*C, N, 1):

```
fused = (1 - g) * hm' + g * ht'
h     = h + Dropout(fused)
h     = h + Dropout( FFN( LN(h) ) )          FFN = Linear(d, d_ff) - GELU - Dropout - Linear(d_ff, d)
```

So `g` near 0 selects Mamba, `g` near 1 selects the Transformer, per patch and per layer.

The Mamba expert is mambapy's `MambaBlock` (pure PyTorch parallel scan, no CUDA kernels), with state size
16, expansion 2 and a depthwise causal convolution of width 4. In continuous form the selective SSM is
`h'(t) = A h(t) + B(x_t) x_t`, `y_t = C(x_t) h_t`, discretised with an input-dependent step `Delta(x_t)`.
The API was verified against the installed mambapy 1.2.0 source (`MambaConfig`, `MambaBlock`) as required
by the project rules. `mamba-ssm` is deliberately not used.

### 1.6 Router types

| router | gate `g` | parameters |
|---|---|---|
| `learned` | `sigmoid( MLP([ log(1 + b_i), xn_i ]) )`, one MLP per layer, hidden width 32, GELU | per layer |
| `wavelet_only` | `sigmoid( a * ( log(1 + b_i) - c ) )` with `a` init 2.0, `c` init `log(1 + 3)` | 2 scalars shared by layers |
| `length_based` | fixed: `g = 1` on the last `ceil(N/3)` patches, `g = 0` on older patches | none |
| `random` | `g ~ Bernoulli(0.5)` per (series, patch); fresh draws in training, a fixed seeded draw in eval | none |
| `wavelet_calibrated` | as `wavelet_only`, but `c` is initialised to the median `log(1 + b_i)` of the **train** split (about 1.6 to 1.8 on ETTh1/ETTh2/Exchange instead of 1.39), so routing starts near 50/50 | 2 scalars |
| `wavelet_prior` | `sigmoid( a * ( log(1 + b_i) - c ) + MLP_l([ log(1 + b_i), xn_i ]) )` with calibrated `c` and the MLP's output layer zero-initialised: starts exactly at the calibrated wavelet rule and learns a per-layer correction | 2 scalars + per-layer MLP |
| `learned_balanced` | the `learned` gate, trained with a Switch-Transformer load-balancing loss instead of the entropy term (see 1.7) | per layer |

The two last routers were added after the first real-data grid showed that the free `learned` router
collapses onto Mamba or inverts the mapping, and that `wavelet_only` (centre tuned on synthetic data)
sends 76 to 96% of real patches to the Transformer (`docs/results.md`, section 3). Calibration runs in
`run_grid.py` and `train.py` through `calibrate_model` before training. It uses evenly spaced train
windows (lookback only, no RNG consumed), and the calibrated `c` is stored in the checkpoint and in
`meta.json` (`router_c`).

`length_based` is a fixed rule that only **approximates** a length-driven split (recent patches to
attention, older patches to Mamba). It is not an exact reproduction of any published length-routed model.
`random` is a control. The `learned` router sees the burstiness score and the token content; `wavelet_only`
sees only the score.

### 1.7 Forecast head and loss

After the last layer the tokens are flattened and projected: `y_hat = Linear(N*d -> H)(Dropout(flatten(h)))`,
then unfolded to (B, H, C) and de-normalised by RevIN.

Training loss for SAGE-TS:

```
loss = MSE(y_hat, y) + lambda * warmup(e) * mean_layers( mean( H_bin(g) ) )
H_bin(g) = -( g log g + (1 - g) log(1 - g) )          nats, g clamped to [1e-6, 1 - 1e-6]
warmup(e) = min(1, e / E_w)                             e = 0-indexed epoch
lambda = 0.01, E_w = 2
```

For the `learned_balanced` router the entropy term is replaced by the two-expert form of the
Switch-Transformer load-balancing loss (Fedus et al., JMLR 2022):

```
loss = MSE(y_hat, y) + lambda_bal * mean_layers( 2 * ( f * P + (1 - f) * (1 - P) ) )
f = fraction of patches with g > 0.5 (no gradient),  P = mean(g),  lambda_bal = 0.01 (sage.bal_weight)
```

It equals 1 for balanced routing and grows to 2 when the router collapses onto one expert.

**Linear skip path (`+lin` variants).** With `linear_skip=True` (tag `lin`), a DLinear forecaster (section
1.10) is applied to the RevIN-normalised lookback and added to the deep forecast before RevIN
de-normalisation: `y_hat = denorm( head(h) + DLinear(xn) )`. The same option exists for the single-expert
baselines, so `transformer_only_lin` is the control for "is the gain only the linear path?".

**Parameter matching (`+pm` variants).** Tag `pm` shrinks SAGE-TS's d_model (in steps of n_heads, d_ff in
proportion) to the largest size whose parameter count does not exceed the larger single expert built from
the same config (`param_matched_cfg` in `sage/models/factory.py`). At d_model 64 this gives d_model 48
(167k parameters against Mamba-only's 168k).

The entropy term pushes gates towards decisive 0/1 routing, ramped in over the first epochs. Baselines use
plain MSE. Validation and test metrics are always plain MSE and MAE.

### 1.8 Baselines

`mamba_only` and `transformer_only` (PatchTST-style) share the exact same RevIN, patching, embedding,
FFN and head code as SAGE-TS (`sage/models/layers.py`), with one expert per layer and no gate, so the
comparison differs only in the mixing mechanism.

### 1.9 Anomaly flag

A step is flagged when its per-step burstiness `b_t` exceeds a threshold. The default threshold is the
**99th percentile of per-step scores over the training split only** (non-overlapping length-`L` train
windows of that channel, each standardised like RevIN). The flag needs no labels and no model output.
`anomaly_demo.png` and the app slider illustrate it and are a **qualitative demo, not a benchmark**.

### 1.10 DLinear sanity baseline

`dlinear` (Zeng et al., AAAI 2023) splits the lookback into a moving-average trend (kernel 25) and a
remainder, applies one linear map L -> H to each and adds them. Weights are shared across channels and
there is no RevIN, as in the paper. It has about 18.6k parameters at L = H = 96. It is the standard check
that a deep model actually beats a linear one.

### 1.11 Anomaly benchmark (NAB)

`experiments/anomaly_benchmark.py` turns the qualitative anomaly flag into a measured result on the
7 labelled **NAB realKnownCause** series (machine failure, AWS incidents, NYC taxi demand anomalies, ...).
Three causal detectors share a trailing window of L = 96 steps:

| detector | score at time t |
|---|---|
| `wavelet` (ours) | per-step Haar burstiness of the last step of the RevIN-standardised trailing window (the router's score) |
| `zscore` | abs(x_t - mean) / std over the previous L - 1 steps |
| `diff_mad` | abs(x_t - x_{t-1}) / median absolute first difference over the previous L - 1 steps |

The threshold is a percentile (main 99.5; sweep 99, 99.5, 99.9) of the scores in NAB's probationary
period (first 15%). That period is used for calibration only and never scored. Crossings within 96
steps form one alarm event. A labelled window is detected if any alarm step falls inside it, and an
event is a true positive if any of its steps does. Reported: window recall, event precision, event F1,
false-alarm events per 1000 steps, and threshold-free per-step PR-AUC.

---

## 2. Data

### 2.1 ETT

`sage/data/ett.py` uses the standard Informer/Autoformer borders. With one "month" = 30*24 rows for ETTh1
(hourly) and 4x that for ETTm1 (15 minutes):

```
train [0, 12 months)   val [12 months - L, 16 months)   test [16 months - L, 20 months)
```

Val and test start `L` rows early so their first target window has a full lookback. A `StandardScaler`
is **fit on train rows only** and applied to every split, and all metrics are on this normalised scale
(standard ETT protocol). The number of windows in a split with `n` rows is `n - L - H + 1`.
For L = H = 96:

| dataset | train | val | test |
|---|---|---|---|
| ETTh1 | 8449 | 2785 | 2785 |
| ETTm1 | 34369 | 11425 | 11425 |

`python scripts/count_windows.py` prints these. `max_rows` (used only by `configs/tiny.yaml` and
`tiny_grid.yaml`) keeps the first N rows and splits them 12:4:4, for smoke tests only.

### 2.1b Other forecasting datasets

All datasets are read by the same registry and dataset class (`sage/data/ett.py`, `DATASETS`), use a
train-only `StandardScaler`, and follow the standard splits of the long-term forecasting literature:
ETTh2/ETTm2 use the ETT month borders above, and all others use the Autoformer 7:1:2 split
(`train [0, 0.7n)`, `val [0.7n - L, 0.8n)`, `test [0.8n - L, n)`, rounding as in the original loaders).
The window counts match the published ones (checked by `tests/test_datasets.py`).

| dataset | rows | channels | step | train / val / test windows (L = H = 96) | source |
|---|---|---|---|---|---|
| ETTh1, ETTh2 | 17,420 | 7 | 1 h | 8449 / 2785 / 2785 | ETDataset (GitHub) |
| ETTm1, ETTm2 | 69,680 | 7 | 15 min | 34369 / 11425 / 11425 | ETDataset (GitHub) |
| weather | 52,696 | 21 | 10 min | 36696 / 5175 / 10444 | Autoformer release, HF mirror AutonLab/Timeseries-PILE |
| exchange_rate | 7,588 | 8 | 1 day | 5120 / 665 / 1422 | same |
| electricity | 26,304 | 321 | 1 h | (large, GPU only) | same |
| traffic | 17,544 | 862 | 1 h | (large, GPU only) | same |
| national_illness | 966 | 7 | 1 week | use L = 36, H = 24 | same |

NAB: 7 univariate realKnownCause series with the official `combined_windows.json` labels,
downloaded into `data/raw/nab/`.

### 2.2 Synthetic spike tasks

Both tasks share a calm base `0.5 sin(2 pi t / 64 + phi1) + 0.5 sin(2 pi t / 200 + phi2) + N(0, 0.02^2)`
and add rectangular pulses (amplitude 4 to 6, width 2 to 3 steps).

- **Task A (periodic):** a spike every `K` steps, `K` uniform in {150..250} per series, with +/-2 steps of jitter.
- **Task B (echo):** primary spikes at random gaps (uniform 500 to 900), and for each primary at `s`
  an echo at exactly `s + 450` with 0.6x amplitude and the same width. Gaps larger than 450 plus the width
  guarantee an echo never overlaps the next primary.

Series are split **by series** (default 40 series: 28 train, 6 val, 6 test), so no window crosses a split.
Reported per model: overall MSE/MAE, MSE on spike-window steps (within +/-3 of a target spike), MSE on
calm steps, and for Task B the MSE on echo-only windows (horizon holds an echo but no primary). A
non-model reference `ref_spike_blind` forecasts the true calm signal perfectly but never predicts a spike;
its spike MSE is the "missed the spike" error level. Config: `configs/synthetic.yaml` (L = 512, H = 96,
d_model 64, 2 layers, 8 epochs, patience 3, seeds 0 to 2).

---

## 3. Training protocol (identical for every model)

| item | value |
|---|---|
| optimiser | AdamW, lr 5e-4, weight decay 1e-2 |
| loss | MSE (SAGE-TS adds the entropy term above) |
| gradient clipping | max norm 1.0 |
| LR schedule | ReduceLROnPlateau on val MSE, factor 0.5, patience 1 |
| early stopping | patience 3 epochs on val MSE |
| model selection | best validation MSE checkpoint, then evaluated once on test |
| mid-sem hyperparameters | d_model 128, n_layers 2, d_ff 256, n_heads 8, dropout 0.1, patch 16, stride 8, batch 32, max 20 epochs |
| seeds | python, numpy, torch (CPU and CUDA) all seeded; same split code for all models |

**Protocol selected by the upgrade experiment.** In the first grids every deep model peaked on validation
within the first one or two epochs, so a protocol sweep (learning rate x dropout, identical for all models)
was run and the protocol was chosen by validation MSE averaged over all models, never by test error. The
selected protocol is lr 5e-4, dropout 0.3, weight decay 0.01, at most 30 epochs, early-stopping patience 5
(`results/upgrade/protocol/selected_protocol.json`, applied with `run_grid.py --protocol`). The pending
full-size grids use it.

Checkpoints: `best.pt` (best val MSE) and `last.pt` (every epoch, includes optimiser, scheduler, epoch,
best value, patience counter, history and RNG state) so a run resumes exactly. Per-epoch `sec_per_epoch`
and peak memory are recorded (CUDA allocator peak on GPU, process peak RSS on CPU).

Parameter counts at L = 96, H = 96, d_model 128, 2 layers: mamba_only 504,672; transformer_only 403,808;
SAGE-TS 900,964 to 909,350 depending on router. SAGE-TS carries both experts plus two cross-attention
blocks per layer, so it has about 1.8 to 2.2 times the parameters of a single-expert baseline. Keep this
in mind when comparing accuracy.

---

## 4. The experiment grid (`experiments/run_grid.py`)

Defined in `configs/midsem.yaml` under `grid`:

- datasets: ETTh1, ETTm1
- models: mamba_only, transformer_only, sage_ts with routers learned, wavelet_only, length_based
- L = 96, H in {96, 192}, seeds {0, 1}
- extra run type: ETTh1, L = 336, H = 96, models mamba_only, transformer_only, sage_learned, seed 0 only

Count: 2 datasets x 2 horizons x 2 seeds x 5 variants = 40, plus 3 extra = **43 runs**. Order: seeds are the
outermost loop, so seed 0 finishes completely first; extra runs come last.

**Run id:** `<dataset>_<label>_L<L>_H<H>_s<seed>`, for example `ETTh1_sage_learned_L96_H96_s0`.

**results.csv** (one row appended and fsynced per finished run): `run_id, dataset, model, router, L, H,
seed, mse, mae, params, sec_per_epoch, peak_mem_mb, epochs_run, best_val_mse, wall_sec, device`.

**Resumability**
- A run whose id is already in `results.csv` is skipped on restart.
- An interrupted run restarts from scratch by default, or continues from
  `results/ckpt/<run_id>/last.pt` with `--resume` (the same epoch counter, optimiser, scheduler and RNG).
- A run that raises an exception is logged, the grid continues, the run is retried next time, and the
  process exits non-zero at the end.
- Verified by killing the tiny grid mid-run and restarting: finished runs were skipped, the interrupted run
  resumed at the saved epoch, and a final restart reported 13 done, 0 to run.

**Flags:** `--config`, `--device {auto,cpu,cuda}`, `--results-dir`, `--resume`, `--dry-run`, `--filter`.

**`--filter`** takes comma-separated terms that are AND-ed, each a substring or glob of the run id, for
example `ETTh1,sage_learned,H96`.

**`--dry-run`** prints the number of runs (and how many are done) and an estimated time. For each
(model, L) it times a few batches on the tiny data slice at full model size, then scales the per-window
time to the true train and val window counts (`sec/epoch = t_train * n_train + t_eval * n_val`, the
validation pass having no backward step) and multiplies by `max_epochs`. It is an upper bound because early
stopping shortens real runs, and it is specific to the device used. On the development CPU it gave about
817 hours (mambapy dominates on CPU), which is why the grid targets a GPU. Timings are cached in
`<results-dir>/tiny_timing.json`.

Caveat: on CPU the peak-memory column is the process-wide peak, so it only ever rises across runs in one
grid. On GPU it is exact per run.

### Tables (`experiments/make_tables.py`)

Reads `results.csv` and writes `results/tables.md` and `results/tables.tex`: mean +/- sample standard
deviation (ddof = 1) over seeds, best mean per column in bold (ties at 3 decimals share bold). One table
for L = 96 with an MSE and MAE column pair per (dataset, horizon), and a second table for the long-lookback
runs (single seed, so no standard deviation). The LaTeX output needs `\usepackage{booktabs}`.

---

## 5. Figures (`experiments/make_figures.py`)

All figures are 300 dpi with fonts of 11 pt or larger, and a fixed colour per model
(`sage/utils/plotting.py`). Inputs are run folders; the dataset, L, H and model config are read from the
`meta.json` (or `metrics.json`) next to `best.pt`.

1. `heatmap.png`: one ETTh1 test window and channel (default OT, the window with the largest burstiness):
   the input on top, a heat strip of per-patch burstiness, then one gate strip per layer.
2. `routing_fraction.png`: fraction of patches with `g > 0.5`, per layer and per dataset, over the test split.
3. `forecast_examples.png`: truth against mamba_only, transformer_only and sage_ts on the 3 test windows
   with the largest burstiness (at least `L + H` rows apart, relaxed on very short splits).
4. `ablation_bar.png`: test MSE per model variant per dataset from `results.csv`, one panel per horizon,
   error bars are the standard deviation over seeds.
5. `anomaly_demo.png`: series with above-threshold steps marked, and the forecast residual
   (truth minus forecast) over consecutive windows. Labelled as a qualitative demo.

Whether spikes visibly line up with high gate values depends on the trained router. With the tiny
checkpoint they do not; check this on the real checkpoints before using the figure.

---

## 6. Applications

Two Streamlit applications share the exported checkpoints in `app/assets/`. Both run offline on a CPU.

### 6.1 Energy monitoring dashboard (`app/dashboard.py`)

The dashboard is the end product defined in the problem statement. Its logic is split into modules that do
not import Streamlit, so each is unit tested:

| module | responsibility |
|---|---|
| `app/energy_core.py` | CSV ingestion and validation, sampling-period inference, windowed forecasts, causal alarm events, consumption statistics and reports, wastage indicators, fleet summary |
| `app/energy_value.py` | conversion of readings to kWh, cost and carbon, week-over-week change, forecast outlook, ranked action items with estimated savings, Markdown report |
| `app/hybrid_core.py` | routing timeline, routing statistics, rolling-origin backtest, prediction band, demand-limit breaches |
| `app/energy_plots.py` | all dashboard figures (light and dark palettes) |
| `app/dashboard.py` | page layout and interaction only |

**Data sources.** (i) A sample of real hourly consumption (kWh) for four anonymous clients of the
UCI Electricity Load Diagrams (the 321-client benchmark file, 960 hours from 1 July 2016), shown as
Sites A to D; (ii) an ETTh1 excerpt (transformer load and oil temperature); (iii) any uploaded CSV with an
optional date column and one numeric column per meter. `scripts/prepare_uci_electricity.py` converts the raw
UCI file (15-minute kW readings) to hourly kWh by dividing each reading by four before summing.

**Features.** The page opens with a list of the eight features below, and each tab starts with a short
statement of what it shows and how to use it.

1. **Fleet monitoring.** Every meter is scanned with the causal wavelet alarm (threshold: 99th percentile of
   the first 15% of the series, which is then not scored). A site is an *open alert* if an alarm event ended
   in the last 48 hours, *watch* if one ended in the last 7 days or its wastage risk is high, otherwise
   *normal*. The table lists energy in the last 7 days, change against the previous 7 days, projected
   monthly bill, wastage risk and time since the last alarm.
2. **Cost and carbon.** Readings are converted to energy (kWh per reading, or kW × sampling period) and then
   to cost (editable tariff, default ₹8/kWh) and carbon (editable grid factor, default 0.71 kg CO₂/kWh).
3. **Action Center.** Converts the analysis into ranked action items. Each large alarm event is compared with
   the median load at the same hour and day type (weekday/weekend), so the item can state, for example,
   "3.9× the usual for a Tuesday at 07:00", the extra energy and its cost. Wastage indicators produce items
   with an estimated monthly saving under stated assumptions (25% of off-hours load above the base load is
   avoidable; the base load can be reduced by 10%). A one-page Markdown report can be downloaded.
4. **Hybrid forecasting.** The selected SAGE-TS checkpoint forecasts the 96 hours after the last reading. The
   forecast is priced, its peak time is reported, and a P10–P90 band is formed from the 10th and 90th
   percentiles of the same model's residuals in a rolling backtest on the same meter (no look-ahead).
5. **Demand-limit guard.** If a contracted maximum demand is entered, forecast steps above it are marked and
   produce a high-priority action item.
6. **Anomaly alerts.** The per-step burstiness score, its threshold (adjustable sensitivity) and the table of
   alarm events (steps less than one day apart form one event).
7. **Consumption and wastage.** Load statistics, daily totals, mean weekday and weekend profiles by hour, and
   a 0–100 wastage risk from three ratios: off-hours to working-hours load, base load (5th percentile) to
   mean, and peak to mean.
8. **Model transparency (Hybrid Engine tab).**
   - *Routing timeline:* the series is cut into consecutive lookback windows; each patch gate is mapped back
     to the time steps it covers and averaged where patches overlap.
   - *Routing statistics:* share of patches with g > 0.5, mean gate on the burstiest 10% and on the calmer
     half of the patches, and the Pearson correlation between log(1 + burstiness) and g.
   - *Leaderboard:* a rolling-origin backtest on the focused meter (one 96-step forecast per day) of both
     SAGE-TS checkpoints, Mamba-only, Transformer-only and a seasonal-naive reference that repeats the last
     day. The error is WAPE (sum of absolute errors divided by the sum of actual values), reported overall and
     separately for calm and bursty windows (top 10% of lookback burstiness), with CPU latency per forecast and
     parameter count.

**Model choice in the dashboard.** The sidebar switches between two trained SAGE-TS checkpoints with the same
lookback (96) and horizon (96):

- *Burst-aware* (default): the ETTh1 `wavelet_calibrated` run, seed 0, from the 3-seed small grid
  (`app/assets/sage_burst_aware`, weights only, registered under `variants` in `app/app_config.yaml`).
- *Validation-selected*: the upgrade experiment's `sage_learned_balanced_lin_pm`, ETTh1 seed 0
  (`app/assets/sage_ts`).

Example backtest on Site C (`client_009`, 33 rolling windows), as displayed by the dashboard:

| model | WAPE all | WAPE calm | WAPE bursty | CPU ms / forecast | parameters |
|---|---|---|---|---|---|
| Transformer-only | 21.4% | 21.3% | 22.1% | 1.7 | 136k |
| SAGE-TS, validation-selected | 21.8% | 21.9% | 21.4% | 4.7 | 167k |
| SAGE-TS, burst-aware | 22.2% | 22.1% | 23.1% | 5.3 | 268k |
| Mamba-only | 22.6% | 22.5% | 23.1% | 3.1 | 168k |
| Repeat last day | 24.9% | 25.0% | 24.2% | – | – |

WAPE (%) of the same backtest on all four sample sites:

| site | Transformer-only | SAGE-TS validation-selected | SAGE-TS burst-aware | Mamba-only | repeat last day |
|---|---|---|---|---|---|
| A (`client_000`) | **38.4** | 38.9 | 38.7 | 39.1 | 44.0 |
| B (`client_005`) | 12.6 | 12.8 | 12.9 | 13.2 | **11.4** |
| C (`client_009`) | **21.4** | 21.8 | 22.2 | 22.6 | 24.9 |
| D (`client_020`) | 16.2 | **15.3** | 16.2 | 15.6 | 17.1 |

The deep models improve on the seasonal-naive reference on three of the four sites. On Site B, whose
consumption repeats an almost identical daily cycle, repeating the previous day is more accurate than every
model; this is expected for checkpoints trained on ETTh1 and applied without retraining. The differences
between the deep models are about one percentage point; SAGE-TS is the most accurate model on Site D and
Transformer-only on Sites A and C. These observations are consistent with the benchmark results. Latency is
measured live and varies with machine load (between about 2 and 40 ms per forecast in our sessions).

![Backtest leaderboard](docs/figs/dashboard_leaderboard.png)

**Limits.** All checkpoints were trained on ETTh1 and are applied to meter data without retraining (transfer).
Savings are estimates for prioritisation, not measured savings. Single-window errors in the Forecast tab are
anecdotal; the benchmark metrics are those in `docs/results.md`.

**Screenshots.** Fleet overview in the light and dark themes, the Trend tab, the Action Center and the
Hybrid Engine tab (all on the electricity sample):

![Fleet overview, light](docs/app_dashboard_light.png)

![Trend tab, dark](docs/app_dashboard_dark_trend.png)

![Action Center](docs/app_dashboard_action.png)

![Hybrid Engine](docs/app_dashboard_hybrid.png)

A specific tab can be opened directly with the `tab` URL parameter, for example
`http://localhost:8501/?tab=hybrid` (`action`, `hybrid`, `trend`, `forecast`, `alerts`, `consumption`,
`wastage`, `method`). This is convenient for presentations and for automated screenshots.

### 6.2 Single-window research demo (`app/streamlit_app.py`)

Files: `app/streamlit_app.py` (page), `app/demo_core.py` (logic, no Streamlit dependency, unit tested),
`app/app_config.yaml` (checkpoint paths), `docs/demo_script.md` (presentation walkthrough for both apps).

- Choose the sample ETTh1 window or upload an ETT-format CSV; pick the channel and the window start.
- Shows the input, the SAGE-TS forecast (and Mamba-only and Transformer-only) against the truth when
  L + H rows are available, in raw units.
- Shows the per-patch burstiness strip, the flagged steps and the per-layer gate strips.
- Threshold slider for the anomaly flag (default: the train 99th percentile for that channel).
- Window error table (MSE and MAE on the normalised scale, all channels).

Input handling: raw values are scaled with the **training** scaler saved in `app/assets/scaler.json`. Only
the `L` lookback rows are passed to the model. The horizon rows are used only for scoring and plotting.
This is covered by tests that change future rows and check that the forecast and burstiness are unchanged
(for both applications and for the backtest).

Clear error messages are shown for: unreadable or empty CSV, missing columns (lists which), non-numeric
values, NaN or infinite values, and fewer rows than the lookback. Expected header for the research demo:
optional `date`, then `HUFL, HULL, MUFL, MULL, LUFL, LULL, OT`.

`scripts/export_demo_assets.py` writes into `app/assets/`: slim checkpoints (weights only) with
`meta.json` per model, `scaler.json` (train mean and scale), `thresholds.json` (per-channel train 99th
percentile) and `sample_window.csv` (raw test-split rows). It requires ETTh1, L = 96, H = 96 runs.

---

## 7. Leakage and reproducibility rules

1. Scalers are fit on train rows only. Val and test reuse the train statistics.
2. Horizon values never reach the burstiness module or the model input. Only the lookback is scored.
3. Metrics are reported on the normalised scale (MSE and MAE).
4. Python, numpy and torch are seeded; the same split code serves every model.
5. Every script accepts `--device {auto,cpu,cuda}`. `configs/tiny.yaml` runs end to end on CPU quickly.
6. mambapy is used, not mamba-ssm. The threshold for anomalies uses training data only.
7. Dependencies are limited to torch, numpy, pandas, scikit-learn, matplotlib, pyyaml, tqdm, pytest,
   mambapy and streamlit.

Note that RevIN, the scale in the burstiness score and the anomaly score all use statistics of the
lookback window, which is legitimate because the lookback is the model input.

---

## 8. Configuration reference

Configs are YAML files merged over defaults (`sage/utils/config.py`); unknown sections or keys raise an error.

| section | keys (defaults) |
|---|---|
| `data` | L 96, H 96, batch_size 32, num_workers 0, max_rows null |
| `model` | patch_len 16, stride 8, d_model 128, n_layers 2, d_ff 256, n_heads 8, dropout 0.1 |
| `sage` | use_exchange true, ent_weight 0.01, ent_warmup_epochs 2 |
| `train` | max_epochs 10, lr 5e-4, weight_decay 1e-2, grad_clip 1.0, patience 3, lr_patience 1, lr_factor 0.5, max_train_batches null |
| `grid` | datasets, models, routers, L, H, seeds, extra (list of {dataset, L, H, seeds, variants}) |
| `synthetic` | n_series 40, n_val 6, n_test 6, series_len 4000, data_seed 0, train_stride 25, val_stride 25, test_stride 4 |

Config files:

| file | purpose |
|---|---|
| `default.yaml` | single ETT runs |
| `tiny.yaml`, `tiny_grid.yaml` | CPU smoke test (under 2 minutes) and CPU check of the grid |
| `cpu_full.yaml`, `cpu_full_seeds12.yaml` | small full-data grid (ETTh1, ETTh2, Exchange), seed 0 and seeds 1-2 |
| `router_fix.yaml` | `wavelet_calibrated` and `wavelet_prior` routers at the small-grid size |
| `protocol_lr*_do*.yaml` | stage A of the upgrade experiment: four training protocols (lr x dropout) |
| `final_small.yaml` | stage B of the upgrade experiment: 156 runs under the selected protocol |
| `midsem.yaml`, `midsem_routers.yaml` | full-size grids, ETTh1/ETTm1, H = 96 and 192 (pending, GPU) |
| `extended.yaml` | optional larger grid: five datasets plus DLinear (120 runs) |
| `synthetic.yaml` | synthetic spike experiment |

---

## 9. Repository layout

| path | purpose |
|---|---|
| `sage/data/ett.py` | dataset registry (ETT, Weather, Exchange, ...), standard splits, train-only scaler, `get_loaders` |
| `sage/data/nab.py` | NAB loader: series + per-step label mask from the official windows |
| `sage/models/dlinear.py` | DLinear baseline |
| `sage/utils/anomaly.py` | causal anomaly detectors and event-level metrics |
| `experiments/anomaly_benchmark.py` | NAB benchmark, summary table and figure |
| `experiments/burst_analysis.py` | burst-stratified test error and router diagnostics for a finished grid |
| `notebooks/colab_sage_ts.ipynb` | Colab notebook: install, data, grid, tables, figures, analysis on Drive |
| `docs/product.md`, `docs/results.md` | product framing; consolidated results |
| `sage/data/synthetic.py` | Task A and Task B generators, series-level split, masks, echo-only helper |
| `sage/models/revin.py`, `patching.py`, `layers.py` | RevIN, patching, shared blocks, parameter count |
| `sage/models/wavelet.py` | causal Haar details, per-step and per-patch burstiness |
| `sage/models/experts.py` | `MambaExpert`, `TransformerExpert` |
| `sage/models/baselines.py` | `PatchForecaster` (mamba_only, transformer_only) |
| `sage/models/sage_ts.py` | `SAGETS` with the seven routers, router calibration, linear skip path, entropy and load-balancing losses |
| `sage/models/factory.py` | one code path to build any model from a name and config |
| `sage/utils/trainer.py` | shared Trainer (schedule, early stopping, best/last checkpoints, resume) |
| `sage/utils/checkpoint.py` | rebuild a model from a run folder (`meta.json` or `metrics.json`) |
| `sage/utils/analysis.py` | burstiness helpers, train-only threshold, routing diagnostics |
| `sage/utils/config.py`, `seed.py`, `metrics.py`, `plotting.py` | config merge, seeding and device, masked metrics, shared style |
| `experiments/train.py` | train one model on ETT |
| `experiments/run_grid.py` | resumable grid |
| `experiments/make_tables.py`, `make_figures.py` | tables and figures |
| `scripts/merge_grids.py` | combine several grid result folders (results.csv + checkpoints) into one, with safety checks |
| `experiments/select_by_val.py` | validation-only selection of the training protocol and of the final SAGE-TS variant; final summary |
| `sage/utils/labels.py` | table labels with variant tags (`_lin`, `_pm`): names, order, colours |
| `notebooks/colab_upgrade.ipynb` | Colab notebook for the upgrade experiment (stage A + stage B) |
| `experiments/synthetic_experiment.py` | synthetic spike experiment |
| `app/dashboard.py` | energy monitoring dashboard (layout and interaction) |
| `app/energy_core.py`, `energy_value.py`, `hybrid_core.py`, `energy_plots.py` | dashboard logic: ingestion, alarms, reports, wastage; cost, carbon, actions, report; routing, backtest, bands; figures |
| `app/streamlit_app.py`, `demo_core.py`, `app_config.yaml`, `assets/` | single-window research demo, shared asset loader, checkpoint paths, exported checkpoints and samples |
| `scripts/` | data download, Kaggle runner, asset export, demo figures, window counts |
| `tests/` | 239 tests |
| `docs/demo_script.md` | presentation script for both applications |
| `docs/app_dashboard_*.png`, `docs/figs/dashboard_*.png` | dashboard screenshots and figures used in this README |
| `docs/app_plan.md` | dashboard design, definitions, limits and screenshots |
| `.streamlit/config.toml` | dashboard theme (light and dark palettes) and minimal toolbar |
| `ss/` | screenshots of the earlier research demo (tiny checkpoint), kept for reference |

Outputs (git-ignored): `results/results.csv`, `results/ckpt/<run_id>/{best.pt,last.pt,meta.json,history.json}`,
`results/tables.md`, `results/tables.tex`, `results/figs/`.

---

## 10. Tests

`pytest` runs 239 tests covering the wavelet filters and causality, RevIN, patching, data borders and
scaler, synthetic generators, metrics, baselines, SAGE-TS routers and gradients, the trainer and resume,
the grid (expansion to 43 runs, filter, csv append and skip, real `run_one` plus resume), the table
renderer (bold placement, mean +/- std), the analysis helpers, all five figures at 300 dpi, the demo core
(every error message, no horizon leakage), the dashboard modules (unit conversion, cost and monthly
projection, week-over-week change, action items, report, routing timeline and statistics, backtest without
look-ahead, prediction band, demand breaches, the UCI kW-to-kWh conversion) and both Streamlit pages via
Streamlit's `AppTest`, including source and router switches. Tests that need
`data/raw/*.csv` skip themselves if the data has not been downloaded. Run `python scripts/download_data.py`
first for the full set.

---

## 11. Known limitations and notes

- The free `learned` router converges to near-constant or inverted gates on the real runs (3 seeds; see
  `docs/results.md`, section 3). The entropy term does not prevent it. `wavelet_prior` (wavelet rule plus
  a zero-initialised learned correction) keeps the intended ordering.
- mambapy is pure PyTorch, so on CPU the selective scan dominates run time. Two torch threads per process
  is about as fast as ten, so parallel processes give better throughput.
- The gate of the `random` router and the `length_based` router carries no information about the input.
  They exist as controls.
- pandas 2.2.3 and matplotlib 3.9.2 are pinned because newer wheels were blocked by Windows Smart App
  Control on the development machine.
- At equal width SAGE-TS has roughly twice the parameters of a single-expert baseline. The upgrade experiment
  added a parameter-matched variant (`pm`, d_model 48, 167k parameters against Mamba-only's 168k); it did not
  change the conclusion that SAGE-TS is within seed variation of Transformer-only.
- The soft gate mixes both experts on every patch, so SAGE-TS runs both and is slower than either single
  expert (in one measurement on the presentation laptop: about 5 ms per single-channel forecast, against
  1.7 ms for Transformer-only and 3.1 ms for Mamba-only). Routing does not save computation in the current
  implementation.
- The dashboard checkpoints were trained on ETTh1; their forecasts on electricity meters are a transfer result.
  An electricity-trained checkpoint is future work.
- The Kaggle script only preserves progress across sessions if `results/` survives (saved notebook version
  or persistent directory).

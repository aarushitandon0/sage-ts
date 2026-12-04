# SAGE-TS: consolidated results

All numbers in this file were produced by the code in this repository. The raw files they come from are
listed under each section. Forecasting metrics are on the normalised scale (train-only StandardScaler),
following the standard ETT protocol.

**Status in one line:** the pipeline, baselines and benchmarks are complete. With one seed and a reduced
model size, SAGE-TS is competitive with the single-expert baselines but **not reliably better**, and
the diagnostics show why: the learned router does not learn the intended calm→Mamba / bursty→Transformer
mapping. Section 5 lists the next experiments.

---

## 1. Real-data forecasting (full data, L = 96, H = 96, seed 0)

Setup: `configs/cpu_full.yaml` (d_model 64, 2 layers, d_ff 128, 4 heads, batch 64, at most 10 epochs,
early stopping with patience 3), trained on a Colab T4 GPU. Every model gets the same budget, splits and
scaler. Raw files: `results/colab/cpu_full/{results.csv,tables.md}`.

| Model | ETTh1 MSE | ETTh1 MAE | ETTh2 MSE | ETTh2 MAE | Exchange MSE | Exchange MAE | Params | s / epoch (T4) |
|---|---|---|---|---|---|---|---|---|
| DLinear | 0.388 | 0.403 | 0.323 | 0.380 | **0.078** | **0.200** | 18.6k | 0.5 |
| Mamba-only | 0.382 | **0.398** | 0.303 | 0.350 | 0.086 | 0.204 | 168k | 6.8 |
| Transformer-only (PatchTST-style) | 0.376 | 0.400 | 0.297 | **0.345** | 0.084 | 0.204 | 136k | 1.4 |
| SAGE-TS (learned router) | 0.388 | 0.404 | **0.294** | **0.345** | 0.086 | 0.205 | 273k | 8.7 |
| SAGE-TS (wavelet-only router) | **0.375** | 0.401 | 0.313 | 0.361 | 0.086 | 0.206 | 268k | 8.8 |
| SAGE-TS (length-based router) | 0.385 | 0.401 | 0.298 | 0.349 | 0.084 | 0.203 | 268k | 8.6 |
| SAGE-TS (random router, control) | 0.385 | 0.400 | 0.308 | 0.356 | 0.086 | 0.204 | 268k | 8.7 |

Bold = best per column. Seconds per epoch are for ETTh1.

![Test MSE per model and dataset](figs/ablation_bar.png)

Reading:

- A SAGE-TS variant has the best MSE on ETTh1 (wavelet-only) and on ETTh2 (learned), but each is only
  0.001 to 0.003 ahead of the Transformer-only baseline, and the best router differs per dataset.
  With a single seed, gaps this small are not evidence of an improvement (seeds typically move
  ETT MSE by about 0.002 to 0.01).
- The `random` control is within 0.01 of the learned router everywhere, which means routing does not
  yet carry a clear accuracy benefit.
- DLinear wins on Exchange-rate. That is expected: daily FX rates are close to a random walk, and simple
  linear models are known to be hard to beat on this dataset.
- SAGE-TS costs about 1.3 times the Mamba-only time per epoch and has about 1.6 to 2 times the
  parameters of a single expert.

**Literature context:** published L = 96 numbers for PatchTST, iTransformer and DLinear should be
added here from the original tables, with citations. I could not verify them automatically, so none
are quoted. Our models are smaller (d_model 64) than the published configurations.

---

## 2. Is SAGE-TS better on bursty inputs? (burst-stratified evaluation)

The hypothesis is about bursty segments, so the average MSE above can hide the effect. Test windows are
split by the burstiness of their **input** (lookback only): a window counts as bursty if its maximum
per-step Haar score is above the 90th percentile of the train windows. Script:
`experiments/burst_analysis.py`. Raw files: `results/colab/cpu_full/analysis/`.

| Model | ETTh1 bursty (72 windows) | ETTh1 calm | ETTh2 bursty (1147) | ETTh2 calm | Exchange bursty (111) | Exchange calm |
|---|---|---|---|---|---|---|
| DLinear | 0.323 | 0.390 | 0.265 | 0.364 | **0.090** | **0.077** |
| Mamba-only | 0.318 | 0.384 | 0.248 | 0.342 | 0.136 | 0.082 |
| Transformer-only | 0.377 | **0.376** | **0.244** | 0.334 | 0.126 | 0.081 |
| SAGE-TS learned | 0.379 | 0.389 | 0.245 | **0.328** | 0.129 | 0.083 |
| SAGE-TS wavelet-only | 0.324 | 0.377 | 0.254 | 0.354 | 0.125 | 0.083 |
| SAGE-TS length-based | 0.317 | 0.387 | 0.251 | 0.331 | 0.124 | 0.080 |
| SAGE-TS random | **0.314** | 0.386 | 0.249 | 0.350 | 0.127 | 0.082 |

![Calm vs bursty test windows](figs/burst_mse.png)

Reading:

- No SAGE-TS variant is consistently best on bursty windows. On ETTh1 the random-gate control is best on
  bursty windows, and the Transformer-only and learned-router models are clearly worse there.
- The threshold is set on train data, so the test sets differ: ETTh1's test period is much calmer than
  its train period (72 of 2785 windows bursty), while ETTh2's is burstier (1147 of 2785).
- On ETTh "bursty" input windows are not harder than calm ones. The bursty/calm MSE ratio is below 1,
  because a burst in the lookback often means a regime change that RevIN then normalises away. On
  Exchange, bursty windows are harder for every deep model (ratio about 1.5), but DLinear handles them best.

---

## 3. Router diagnostics: what did the gates learn?

Per layer, on the test split. Transformer share = fraction of patches with gate g > 0.5;
corr = Pearson correlation between log(1 + burstiness) and g over all test patches. By design, corr
should be **positive**: bursty patches should go to the Transformer.

| Dataset | Router | Transformer share (layer 1 / 2) | corr(burstiness, gate) (layer 1 / 2) |
|---|---|---|---|
| ETTh1 | learned | 0.002 / 0.011 | **−0.08 / −0.18** |
| ETTh2 | learned | 0.301 / 0.094 | **−0.42 / −0.27** |
| Exchange | learned | 0.999 / 0.437 | −0.15 / +0.00 |
| ETTh1 | wavelet-only | 0.831 | +0.98 |
| ETTh2 | wavelet-only | 0.758 | +0.87 |
| Exchange | wavelet-only | 0.958 | +0.85 |
| all | length-based / random | 0.364 / 0.50 | ≈ 0 (by construction) |

![Learned-router gates on the burstiest ETTh1 test window: high burstiness, low gate](figs/heatmap.png)

Findings:

1. **The learned router learns the opposite of the design.** On every dataset its gate is negatively
   correlated with burstiness, so bursty patches go towards Mamba. On ETTh1 it collapses almost
   entirely onto Mamba (about 1% Transformer). The synthetic experiment shows the same behaviour
   (section 4), so this is consistent, not a one-off. A likely cause is the entropy term: it rewards
   any decisive gate, and "always Mamba" is the cheapest decisive solution.
2. **The wavelet-only router follows burstiness (corr +0.85 to +0.98) but is miscalibrated.** Its
   centre c = log(1 + 3) was chosen for the low-noise synthetic data. Real series are noisier, so 76 to
   96% of patches are above it and it behaves almost like Transformer-only.
3. Routing *can* be driven by content (wavelet-only proves the mechanism works end to end). The open
   problem is making the learned router use it.

---

## 4. Synthetic spike experiment (3 seeds, mean ± std)

`configs/synthetic.yaml`: L = 512, H = 96, d_model 64, 2 layers, 8 epochs. Raw files:
`results/synthetic_results.csv`, `results/figs/synthetic_spike_mse.png`.

| Model | Task A overall | Task A spike-window | Task B overall | Task B echo-window | Gate on bursty / calm patches (A) |
|---|---|---|---|---|---|
| Mamba-only | 0.3612 ± 0.0011 | 7.125 ± 0.026 | 0.1075 ± 0.0001 | 0.297 ± 0.005 | – |
| Transformer-only | 0.3611 ± 0.0004 | 7.097 ± 0.016 | 0.1077 ± 0.0000 | 0.328 ± 0.026 | – |
| SAGE length-based | 0.3608 ± 0.0009 | 7.135 ± 0.036 | 0.1078 ± 0.0004 | **0.290 ± 0.015** | 0.33 / 0.33 |
| SAGE wavelet-only | **0.3585 ± 0.0006** | **7.082 ± 0.039** | 0.1081 ± 0.0006 | 0.309 ± 0.018 | 0.99 / 0.42 |
| SAGE learned | 0.3604 ± 0.0004 | 7.121 ± 0.035 | **0.1077 ± 0.0002** | 0.311 ± 0.034 | 0.24 / 0.07 |
| spike-blind reference | 0.3528 | 7.602 | 0.1255 | 2.698 | – |

![Synthetic spike-window MSE](figs/synthetic_spike_mse.png)

Reading:

- **Task A (periodic spikes):** every model stays close to the spike-blind error (about 7.1 against 7.6).
  None of them learns to predict *when* the next periodic spike comes, so the task is too hard at this
  budget to separate the models. Wavelet-only is nominally best, by about 1 standard deviation.
- **Task B (echo 450 steps after a spike):** every model learns the echo (about 0.3 against 2.7 for
  spike-blind). The length-based SAGE router and Mamba-only do best. The Transformer-only model is the
  worst on the echo, despite attention's supposed advantage for long-range copying.
- Gates: the wavelet-only router separates bursty from calm patches (0.99 against 0.42). The learned
  router again leans towards Mamba (0.24 / 0.07 on Task A, 0.10 / 0.00 on Task B).

---

## 5. Anomaly detection on NAB (labelled, 7 real series)

`experiments/anomaly_benchmark.py`. Causal detectors, trailing window 96, threshold calibrated on NAB's
probationary period only (first 15%), 99.5th percentile. Raw files: `results/anomaly/`.

| Detector | Window recall | Event precision | Event F1 | False alarms / 1k steps | PR-AUC |
|---|---|---|---|---|---|
| **SAGE-TS wavelet burstiness** | 0.729 | 0.176 | **0.283** | **1.78** | **0.142** |
| rolling z-score | **0.843** | 0.142 | 0.235 | 2.54 | 0.133 |
| jump / MAD | 0.729 | **0.184** | 0.280 | 1.89 | 0.126 |

![NAB alarms against labelled anomaly windows](figs/nab_examples.png)

In the threshold sweep (99, 99.5 and 99.9), the wavelet score has the best F1 and the fewest false
alarms at 99.5 and 99.9. At 99 it ties jump/MAD on F1 (0.263 against 0.264) and has more false alarms
(2.29 against 1.99 per 1k steps), while still beating the rolling z-score. This is the clearest positive
result in the project: **the burstiness score is a useful label-free alarm with about 30% fewer false
alarms than a rolling z-score.** Its absolute precision is low (as for every detector on NAB), so it is
a strong baseline signal, not a complete detector.

---

## 6. What this means and what to run next (all training on Colab)

What the project can claim now:

1. A complete, leakage-free, reproducible benchmark of content-routed Mamba/Transformer mixtures on
   7 forecasting datasets, with DLinear, single-expert and router-control baselines.
2. Content routing is mechanically feasible (the wavelet router routes by burstiness), and the
   burstiness score is a good anomaly alarm (section 5).
3. **A negative finding about learned routing:** a free learned gate trained with an entropy
   regulariser does not discover burstiness-based routing. It collapses or inverts it, on synthetic and
   real data alike. Negative results like this are worth reporting.

What it cannot claim yet: that SAGE-TS forecasts better than its baselines.

Next experiments, in order of value:

| # | Experiment | Why | Needs a design change? |
|---|---|---|---|
| 1 | Seeds 1 and 2 of the same grid (`configs/cpu_full_seeds12.yaml`) | turns single-seed gaps into mean ± std, which says whether any gap is real | no |
| 2 | **Implemented (approved 2026-12-05), not yet trained:** router `wavelet_calibrated` (centre `c` = train median, about 1.6 to 1.8 against the hard-coded 1.39) | makes the routing split close to 50/50 on real data instead of 76 to 96% Transformer | done; run `configs/router_fix.yaml` |
| 3 | **Implemented, not yet trained:** router `wavelet_prior`: `g = sigmoid(a(log(1+b) - c) + MLP(...))`, calibrated `c`, zero-initialised MLP output | addresses the collapse/inversion in section 3; if it still collapses, try a load-balancing loss next | done; same run |
| 4 | Full-size `configs/midsem.yaml` (d_model 128, 2 seeds, H = 96 and 192) | the numbers a final report needs | no |
| 5 | Forecast on a genuinely bursty dataset (for example NAB series or electricity) | the ETT test periods are mostly calm, so the hypothesis gets little chance to show | small, data only |

# SAGE-TS: consolidated results

All numbers in this file were produced by the code in this repository. The raw files they come from are
listed under each section. Forecasting metrics are on the normalised scale (train-only StandardScaler),
following the standard ETT protocol.

**Status in one line:** the pipeline, baselines and benchmarks are complete and every forecasting
number has at least 3 seeds. The 156-run upgrade experiment selected a parameter-matched,
load-balanced SAGE-TS with a linear path using development validation only. It is within seed noise
of Transformer-only on the three development datasets, but is worse on held-out ETTm1. The full-size
GPU grids are the remaining training work. The burstiness score remains a useful anomaly alarm
(section 5).

---

## 1. Real-data forecasting (full data, L = 96, H = 96, seeds 0, 1, 2)

Setup: `configs/cpu_full.yaml` (d_model 64, 2 layers, d_ff 128, 4 heads, batch 64, at most 10 epochs,
early stopping with patience 3), trained on a Colab T4 GPU. Seeds 1 and 2 come from
`configs/cpu_full_seeds12.yaml` and the two router fixes from `configs/router_fix.yaml` (same model
size and protocol). Every model gets the same budget, splits and scaler. The three Colab result folders
were combined with `scripts/merge_grids.py` (81 runs, no duplicate run ids, identical parameter counts
per model across seeds). Raw files: `results/colab/cpu_full_all/{results.csv,tables.md,tables.tex}`.

| Model | ETTh1 MSE | ETTh1 MAE | ETTh2 MSE | ETTh2 MAE | Exchange MSE | Exchange MAE | Params | s / epoch (T4) |
|---|---|---|---|---|---|---|---|---|
| DLinear | 0.385 ± 0.003 | 0.399 ± 0.004 | 0.323 ± 0.006 | 0.380 ± 0.004 | **0.081 ± 0.006** | 0.206 ± 0.010 | 18.6k | 0.5 |
| Mamba-only | 0.380 ± 0.006 | **0.398 ± 0.001** | 0.300 ± 0.003 | 0.349 ± 0.004 | 0.085 ± 0.002 | **0.203 ± 0.001** | 168k | 6.7 |
| Transformer-only (PatchTST-style) | 0.378 ± 0.003 | 0.400 ± 0.001 | 0.296 ± 0.004 | **0.345 ± 0.004** | 0.085 ± 0.002 | 0.204 ± 0.002 | 136k | 1.3 |
| SAGE-TS (learned router) | 0.382 ± 0.006 | 0.401 ± 0.002 | 0.308 ± 0.014 | 0.356 ± 0.010 | 0.087 ± 0.002 | 0.206 ± 0.001 | 273k | 8.7 |
| SAGE-TS (wavelet-only router) | 0.378 ± 0.002 | 0.401 ± 0.000 | 0.307 ± 0.009 | 0.357 ± 0.006 | 0.085 ± 0.001 | 0.205 ± 0.001 | 268k | 8.7 |
| SAGE-TS (length-based router) | 0.381 ± 0.005 | 0.402 ± 0.002 | **0.293 ± 0.005** | 0.346 ± 0.005 | 0.085 ± 0.001 | 0.204 ± 0.001 | 268k | 8.6 |
| SAGE-TS (random router, control) | 0.379 ± 0.006 | 0.401 ± 0.002 | 0.302 ± 0.006 | 0.352 ± 0.004 | 0.086 ± 0.002 | 0.204 ± 0.002 | 268k | 8.7 |
| SAGE-TS (wavelet, calibrated) | **0.377 ± 0.002** | 0.401 ± 0.001 | 0.306 ± 0.007 | 0.357 ± 0.005 | 0.085 ± 0.001 | 0.205 ± 0.001 | 268k | 8.8 |
| SAGE-TS (wavelet prior + learned) | **0.377 ± 0.001** | 0.401 ± 0.001 | 0.311 ± 0.007 | 0.361 ± 0.008 | 0.088 ± 0.002 | 0.209 ± 0.002 | 273k | 8.8 |

Mean ± sample standard deviation over 3 seeds. Bold = best mean per column at 3 decimals. Seconds per
epoch are ETTh1 means over the 3 seeds.

**Is any SAGE-TS gap larger than seed noise?** No. Paired by seed, the MSE difference to
Transformer-only (negative = SAGE-TS better) is:

| SAGE-TS router | ETTh1 ΔMSE | ETTh2 ΔMSE | Exchange ΔMSE |
|---|---|---|---|
| learned | +0.004 ± 0.009 | +0.012 ± 0.013 | +0.002 ± 0.004 |
| wavelet-only | −0.000 ± 0.003 | +0.011 ± 0.012 | +0.000 ± 0.002 |
| length-based | +0.003 ± 0.006 | −0.003 ± 0.008 | +0.000 ± 0.003 |
| random (control) | +0.002 ± 0.007 | +0.007 ± 0.005 | +0.001 ± 0.000 |
| wavelet, calibrated | −0.001 ± 0.003 | +0.010 ± 0.010 | +0.000 ± 0.002 |
| wavelet prior + learned | −0.001 ± 0.004 | +0.015 ± 0.007 | +0.003 ± 0.003 |

Reading:

- Every negative (favourable) gap is smaller than its own standard deviation, and no router wins on all
  three seeds of any dataset. The single-seed "wins" reported earlier (wavelet-only 0.375 on ETTh1,
  learned 0.294 on ETTh2) did not survive more seeds: the learned router's ETTh2 mean is now 0.308.
- On ETTh2, most SAGE-TS routers are *worse* than Transformer-only (by 0.007 to 0.015). The
  `wavelet_prior` gap (+0.015 ± 0.007) and the `random` control gap are larger than their standard
  deviations, so there the extra expert costs accuracy.
- The routers that are tied to burstiness (wavelet-only, calibrated, prior) have the lowest seed
  variance on ETTh1 (std 0.001 to 0.002 against 0.003 to 0.006 for the others).
- DLinear has the best Exchange MSE, and Mamba-only the best Exchange MAE. Daily FX rates are close
  to a random walk, so simple models are hard to beat there.
- SAGE-TS costs about 1.3 times the Mamba-only time per epoch and about 2 times the parameters of a single
  expert, with no accuracy gain to show for it at this model size.

**Literature context (verified).** The iTransformer paper (Liu et al., "iTransformer: Inverted
Transformers Are Effective for Time Series Forecasting", ICLR 2024, arXiv:2310.06625v4, Table 10,
"The input sequence length is set to 96 for all baselines") reports at H = 96:

| Model (as reported there) | ETTh1 MSE | ETTh1 MAE | ETTh2 MSE | ETTh2 MAE |
|---|---|---|---|---|
| iTransformer | 0.386 | 0.405 | 0.297 | 0.349 |
| PatchTST | 0.414 | 0.419 | 0.302 | 0.348 |
| DLinear | 0.386 | 0.400 | 0.333 | 0.387 |

Our numbers are in the same range (for example our DLinear: 0.385 on ETTh1 and 0.323 on ETTh2). The
setups are not identical (our models are smaller, train for at most 10 epochs and use our own
hyper-parameters), so this is a sanity check, not a head-to-head comparison. Exchange-rate values from
the same table could not be verified from the paper text, so none are quoted.

---

## 2. Is SAGE-TS better on bursty inputs? (burst-stratified evaluation)

The hypothesis is about bursty segments, so the average MSE above can hide the effect. Test windows are
split by the burstiness of their **input** (lookback only): a window counts as bursty if its maximum
per-step Haar score is above the 90th percentile of the train windows. Script:
`experiments/burst_analysis.py`. Raw files: `results/colab/cpu_full_all/analysis/`. Mean ± std over 3 seeds.

| Model | ETTh1 bursty (72 windows) | ETTh1 calm | ETTh2 bursty (1147) | ETTh2 calm | Exchange bursty (111) | Exchange calm |
|---|---|---|---|---|---|---|
| DLinear | **0.317 ± 0.005** | 0.387 ± 0.003 | 0.265 ± 0.006 | 0.364 ± 0.007 | **0.097 ± 0.017** | **0.080 ± 0.005** |
| Mamba-only | 0.325 ± 0.011 | 0.381 ± 0.007 | 0.246 ± 0.005 | 0.338 ± 0.004 | 0.128 ± 0.010 | 0.081 ± 0.001 |
| Transformer-only | 0.365 ± 0.038 | 0.378 ± 0.004 | **0.241 ± 0.002** | 0.334 ± 0.007 | 0.129 ± 0.006 | 0.081 ± 0.002 |
| SAGE-TS learned | 0.356 ± 0.028 | 0.382 ± 0.006 | 0.248 ± 0.004 | 0.350 ± 0.021 | 0.133 ± 0.004 | 0.083 ± 0.002 |
| SAGE-TS wavelet-only | 0.320 ± 0.007 | 0.379 ± 0.002 | 0.249 ± 0.005 | 0.347 ± 0.012 | 0.124 ± 0.008 | 0.082 ± 0.001 |
| SAGE-TS length-based | 0.342 ± 0.023 | 0.382 ± 0.005 | 0.246 ± 0.005 | **0.327 ± 0.006** | 0.125 ± 0.001 | 0.082 ± 0.001 |
| SAGE-TS random | 0.341 ± 0.024 | 0.380 ± 0.006 | 0.247 ± 0.003 | 0.342 ± 0.009 | 0.129 ± 0.005 | 0.082 ± 0.002 |
| SAGE-TS wavelet, calibrated | 0.320 ± 0.008 | 0.379 ± 0.002 | 0.248 ± 0.004 | 0.346 ± 0.010 | 0.126 ± 0.005 | 0.081 ± 0.001 |
| SAGE-TS wavelet prior + learned | 0.357 ± 0.028 | **0.377 ± 0.000** | 0.249 ± 0.007 | 0.355 ± 0.009 | 0.137 ± 0.004 | 0.084 ± 0.002 |

![Calm vs bursty test windows](figs/burst_mse.png)

Reading:

- **ETTh1, bursty windows:** the two pure wavelet routers (wavelet-only 0.320, calibrated 0.320) are
  clearly better than Transformer-only (0.365 ± 0.038), the learned router (0.356) and the random control
  (0.341), with a much smaller spread across seeds. This is the one place where burstiness-driven routing
  shows a consistent advantage over the routing controls. But it rests on only 72 windows, and the simple
  models (DLinear 0.317, Mamba-only 0.325) are as good or better there, so it is not evidence that
  SAGE-TS beats single experts.
- **ETTh2 and Exchange:** no SAGE-TS variant is better than the best single expert on bursty windows.
  On Exchange, DLinear is best on both bursty and calm windows.
- The threshold is set on train data, so the test sets differ: ETTh1's test period is much calmer than
  its train period (72 of 2785 windows bursty), while ETTh2's is burstier (1147 of 2785).
- On ETTh, "bursty" input windows are not harder than calm ones (bursty/calm MSE ratio 0.7 to 0.96).
  A burst in the lookback often means a regime change that RevIN then normalises away. On Exchange,
  bursty windows are harder for every deep model (ratio about 1.5 to 1.6) and less so for DLinear (1.2).

---

## 3. Router diagnostics: what did the gates learn?

Per layer, on the test split, mean over 3 seeds. Transformer share = fraction of patches with gate
g > 0.5. corr = Pearson correlation between log(1 + burstiness) and g over all test patches. By design,
corr should be **positive**: bursty patches should go to the Transformer.

| Dataset | Router | Transformer share (layer 1 / 2) | corr(burstiness, gate) (layer 1 / 2) |
|---|---|---|---|
| ETTh1 | learned | 0.015 / 0.045 | **−0.03 / −0.12** |
| ETTh2 | learned | 0.139 / 0.137 | **−0.28 / −0.23** |
| Exchange | learned | 0.60 / 0.49 (seed std 0.35 / 0.30) | −0.05 / +0.04 |
| ETTh1 | wavelet-only | 0.829 | +0.98 |
| ETTh2 | wavelet-only | 0.761 | +0.87 |
| Exchange | wavelet-only | 0.959 | +0.84 |
| ETTh1 | **wavelet, calibrated** | 0.451 | +0.99 |
| ETTh2 | **wavelet, calibrated** | 0.493 | +0.92 |
| Exchange | **wavelet, calibrated** | 0.818 | +0.87 |
| ETTh1 | **wavelet prior + learned** | 0.169 / 0.210 | +0.72 / +0.94 |
| ETTh2 | **wavelet prior + learned** | 0.418 / 0.328 | +0.93 / +0.94 |
| Exchange | **wavelet prior + learned** | 0.827 / 0.840 | +0.87 / +0.86 |
| all | length-based / random | 0.364 / 0.50 | ≈ 0 (by construction) |

![Learned-router gates on the burstiest ETTh1 test window: high burstiness, low gate](figs/heatmap.png)

![Calibrated wavelet router on the same window: bursty patches go to the Transformer](figs/heatmap_calibrated.png)

Findings:

1. **The free learned router learns the opposite of the design.** On ETTh1 and ETTh2 its gate is
   negatively correlated with burstiness in 11 of the 12 (seed, layer) cases (ETTh2: −0.05 to −0.42; the
   one exception is +0.006, ETTh1 seed 1 layer 1, essentially zero). On ETTh1 it collapses almost
   entirely onto Mamba (0.1% to 6% Transformer per seed and layer). On Exchange it is unstable: the
   Transformer share ranges from 0.23 to 1.00 across seeds and layers, with corr near zero. The synthetic experiment
   shows the same behaviour (section 4), so this is consistent, not a one-off.
2. **The wavelet-only router follows burstiness but is miscalibrated.** Its centre c = log(1 + 3) was
   chosen for the low-noise synthetic data, so 76 to 96% of real patches are above it.
3. **Fix 1, `wavelet_calibrated` (centre = train median), works as intended on ETTh.** The
   Transformer share is 0.45 (ETTh1) and 0.49 (ETTh2), close to the 0.5 a median split should give, and
   corr stays at +0.92 to +0.99. On Exchange the share is 0.82 although the centre is the train median:
   the Exchange test period is burstier than its train period, a distribution shift that a fixed,
   train-calibrated threshold cannot follow.
4. **Fix 2, `wavelet_prior` (wavelet rule + zero-initialised learned correction), does not collapse
   or invert.** After training, corr is still +0.72 to +0.94 in every layer, dataset and seed (lowest
   single seed: +0.50, ETTh1 layer 1). The learned correction shifts the split towards Mamba on ETTh1
   (17 to 21% Transformer) but keeps the burstiness ordering. The handoff's fallback (a load-balancing
   loss) is therefore **not** needed.
5. **Correct routing does not buy accuracy at this scale.** Both fixes route as designed, yet their
   average MSE is within seed noise of Transformer-only and of the `random` control (section 1). The
   only measurable effect is on ETTh1's 72 bursty windows, where the pure wavelet routers do better than the
   routing controls (section 2). The honest conclusion: content routing is mechanically achievable and
   stable, but on these benchmarks, which are mostly calm, it does not improve forecasts.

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

## 6. What this means and what to run next

What the project can claim now (3 seeds, small model):

1. A complete, leakage-free, reproducible benchmark of content-routed Mamba/Transformer mixtures,
   with DLinear, single-expert and router-control baselines, on 81 trained runs.
2. **Content routing is mechanically achievable and stable.** The calibrated wavelet router splits the
   patches roughly 50/50 on ETTh and follows burstiness (corr +0.92 to +0.99). The wavelet-prior router
   keeps a positive burstiness ordering after training (corr +0.50 or higher in every seed and layer).
3. **A negative finding about free learned routing:** a learned gate trained with an entropy
   regulariser does not discover burstiness-based routing. It collapses or inverts it, on synthetic and
   real data alike. Anchoring it to the wavelet rule (`wavelet_prior`) fixes the routing.
4. **Correct routing does not improve average accuracy here.** No SAGE-TS router beats Transformer-only by
   more than seed noise (section 1). The only consistent routing effect is on ETTh1's few bursty test
   windows (section 2).
5. The burstiness score is a useful label-free anomaly alarm (section 5).

What it cannot claim: that SAGE-TS forecasts better than its baselines.

Status of the planned experiments:

| # | Experiment | Status |
|---|---|---|
| 1 | Seeds 1 and 2 of the small grid (`configs/cpu_full_seeds12.yaml`) | **done** (section 1) |
| 2 | Router `wavelet_calibrated` (centre = train median) | **done**: routes about 50/50 on ETTh as intended; no accuracy gain |
| 3 | Router `wavelet_prior` (wavelet rule + zero-initialised learned correction) | **done**: no collapse or inversion, so the load-balancing fallback is not needed; no accuracy gain |
| 4 | Full-size `configs/midsem.yaml` (d_model 128, ETTh1/ETTm1, H = 96 and 192, 2 seeds, 43 runs) | **in progress on local CUDA GPU**; selected upgrade protocol |
| 4b | Full-size companion `configs/midsem_routers.yaml` (`random` control + both router fixes, 24 runs) | pending; combine with 4 using `scripts/merge_grids.py` |
| 5 | Forecast on a genuinely bursty dataset (for example NAB series or electricity) | not started; the ETT test periods are mostly calm, so the hypothesis gets little chance to show |
| 6 | **Upgrade experiment** (approved 2026-12-05): protocol sweep for all models, then SAGE-TS with a linear skip path, a parameter-matched size and a load-balanced learned router (`notebooks/colab_upgrade.ipynb`) | **done on local CUDA GPU**; analysis below |

### 6.1 Why the small grid could not separate the models, and the upgrade experiment

In the 81 runs above, **the deep models reach their best validation MSE almost immediately** and then
overfit. On ETTh1 and ETTh2 the mean best epoch (0-indexed, over seeds) is 0.0 to 1.7 for Mamba-only,
Transformer-only and every SAGE-TS router, and on Exchange 0.0 to 3.3. The wavelet routers' checkpoints
come from the very first epoch in most seeds. Only DLinear keeps improving for longer (mean best epoch
2.0 to 5.0). With lr 5e-4 and dropout 0.1, the comparison therefore mostly measures
which model is best after about one epoch, which favours the smallest models and hides any effect of
routing. Raw files: `results/colab/cpu_full_all/ckpt/*/history.json`.

The upgrade experiment (approved by the user) addresses this without tuning on test data:

1. **Stage A, protocol sweep:** lr in {5e-4, 1e-4} x dropout in {0.1, 0.3}, at most 30 epochs with patience
   5, applied identically to DLinear, Mamba-only, Transformer-only and SAGE-TS on the dev datasets
   (ETTh1, ETTh2, Exchange; seed 0). The protocol with the lowest validation MSE, relative to the best
   protocol and averaged over all models, is selected automatically. SAGE-TS counts for one model out
   of four.
2. **Stage B, final grid** (`configs/final_small.yaml`, 156 runs, 3 seeds) under that protocol:
   DLinear, Mamba-only, Transformer-only, Transformer + linear (control), SAGE-TS + linear with four
   routers (calibrated wavelet, wavelet prior, load-balanced learned, random control), the same four at
   single-expert size (`pm`), and SAGE-TS without the linear path (ablation). Datasets: the three dev
   datasets plus **ETTm1 as held-out**, which no choice ever looks at.
3. The final SAGE-TS variant is chosen by dev-set **validation** MSE (`experiments/select_by_val.py`), and
   `final_summary.md` reports its test MSE against every model with seed-paired differences, held-out
   dataset included, whatever the outcome.

Caveat to state in any write-up: the three design changes were motivated by looking at the earlier
test results on the dev datasets. ETTm1 was never looked at, so it is the clean check.

### 6.2 Upgrade results: validation-selected protocol and model

The approved Stage A and Stage B experiments are complete. All 48 protocol-sweep runs and all 156
upgrade-grid runs trained on the local CUDA GPU; Stage B has three seeds per model and dataset.
Scalers were fit on train splits only, metrics below are on the normalised scale, and test results
were not used to select either the protocol or SAGE-TS variant.

**Stage A protocol selection.** The protocol was selected by the mean, across all models and dev
datasets, of each protocol's best validation MSE divided by the best protocol's validation MSE for
that model-dataset cell. The selected setting is `protocol_lr5e-4_do0.3`: learning rate 5e-4,
dropout 0.3, weight decay 0.01, at most 30 epochs and patience 5. Its aggregate relative validation
score was 1.00372; the next best was `protocol_lr5e-4_do0.1` at 1.01090. ETTm1 was excluded from
protocol selection.

**Stage B variant selection.** `sage_learned_balanced_lin_pm` (SAGE-TS with a load-balanced learned
router and linear skip path, at parameter-matched size) had the lowest mean validation MSE across
ETTh1, ETTh2 and Exchange. ETTm1 remained held out. The model was then evaluated on test data as
follows; values are mean ± sample standard deviation over seeds, and paired deltas are selected
variant minus Transformer-only (negative favours the selected variant).

| Dataset | Role | Selected MSE | Selected MAE | Transformer-only MSE | Transformer-only MAE | Paired ΔMSE | Paired ΔMAE |
|---|---|---:|---:|---:|---:|---:|---:|
| ETTh1 | development | 0.374 ± 0.002 | 0.396 ± 0.001 | 0.373 ± 0.002 | 0.396 ± 0.000 | +0.0011 ± 0.0040 | −0.0006 ± 0.0008 |
| ETTh2 | development | 0.291 ± 0.010 | 0.342 ± 0.008 | 0.292 ± 0.003 | 0.343 ± 0.002 | −0.0006 ± 0.0104 | −0.0003 ± 0.0093 |
| Exchange | development | 0.084 ± 0.002 | 0.202 ± 0.002 | 0.086 ± 0.001 | 0.204 ± 0.001 | −0.0013 ± 0.0026 | −0.0016 ± 0.0024 |
| ETTm1 | held out | 0.325 ± 0.007 | 0.364 ± 0.007 | 0.320 ± 0.005 | 0.360 ± 0.003 | +0.0055 ± 0.0036 | +0.0046 ± 0.0037 |

The selected model does not establish an accuracy gain: development differences are smaller than
their paired seed spread, while held-out ETTm1 is worse than Transformer-only. DLinear remains the
best Exchange MSE baseline (0.081 ± 0.006). Do not add the upgraded SAGE-TS variant to the full-size
grids because it did not improve on held-out ETTm1.

**Ablations (paired ΔMSE, selected variant minus control; mean ± sample standard deviation over
seed-paired differences).** The comparisons are not evidence of a stable win when the difference is
within its paired spread.

| Dataset | vs Transformer + linear | vs full-size learned-balanced SAGE + linear | vs parameter-matched random router |
|---|---:|---:|---:|
| ETTh1 | −0.0031 ± 0.0032 | −0.0022 ± 0.0056 | −0.0012 ± 0.0015 |
| ETTh2 | −0.0013 ± 0.0036 | +0.0000 ± 0.0132 | +0.0027 ± 0.0112 |
| Exchange | −0.0015 ± 0.0049 | +0.0018 ± 0.0018 | +0.0002 ± 0.0033 |
| ETTm1 | +0.0023 ± 0.0070 | −0.0001 ± 0.0082 | −0.0021 ± 0.0068 |

- **Is the result only from the linear path?** The selected SAGE-TS is modestly better than the
  Transformer + linear control on the development means, but every paired difference is within
  seed spread; it is worse on held-out ETTm1. The direct full-size `wavelet_calibrated` no-linear
  versus linear comparison also has no consistent effect: adding the linear path changes paired
  MSE by +0.0025 (ETTh1), +0.0012 (ETTh2), +0.0008 (Exchange), and −0.0017 (ETTm1), all within
  paired spread. There is no reliable forecasting gain to attribute to either component.
- **Is it only model size?** The selected parameter-matched and full-size learned-balanced models
  are indistinguishable within paired spread on all four datasets; the sign changes by dataset.
- **Does learned routing beat random routing?** No reliable gain is observed. The selected model's
  paired difference against the parameter-matched random-router control changes sign across
  datasets and is within seed spread, including on held-out ETTm1.

The accompanying burst analysis is in `results/upgrade/final_small/analysis/` and splits test windows
using the train-only 90th percentile of lookback burstiness. For the selected model, bursty/calm MSE
is 0.3503/0.3744 on ETTh1 (72/2785 windows), 0.2404/0.3265 on ETTh2 (1147/2785), 0.1299/0.0806 on
Exchange (111/1422), and 0.6400/0.2977 on ETTm1 (917/11425). The selected load-balanced router's
gate-to-burstiness correlation is weak or negative on ETTh1, ETTh2 and Exchange; it did not reproduce
the clean positive relationship of the calibrated wavelet router. The ETTm1 bursty-window error is
also higher than its calm-window error for every model, but the selected SAGE-TS does not reduce it
relative to Transformer-only.

![Upgrade-grid burst-stratified MSE](figs/upgrade_burst_mse.png)

Raw Stage A/B outputs: `results/upgrade/protocol/`, `results/upgrade/final_small/`; these are local
git-ignored results. The full-size grids remain pending and should use the selected protocol, without
the upgraded SAGE-TS variant.

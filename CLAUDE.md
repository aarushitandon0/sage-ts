# SAGE-TS: project context for Claude Code

Goal: time series forecasting model that routes patches between a Mamba expert
(calm segments) and a Transformer expert (bursty segments) using a wavelet
burstiness score computed from the input content, not from sequence length.
Experts exchange information via cross-attention inside every layer.
The burstiness score can also flag anomalies.

Mid-sem scope (do NOT build more than this unless asked):
- Synthetic spike experiments (Task A periodic spikes, Task B spike echo)
- Real data: ETTh1 and ETTm1, multivariate, lookback 96, horizons 96 and 192, seeds 0 and 1
- Models: mamba_only, transformer_only (PatchTST-style), sage_ts with router types
  {length_based, wavelet_only, learned, random}
- Figures + small demo app

Extended scope (requested by the user on 2026-12-05, "complete the project"):
- More forecasting datasets via the registry in sage/data/ett.py (ETTh2, ETTm2, weather,
  exchange_rate, electricity, traffic, national_illness; standard splits)
- DLinear sanity baseline (sage/models/dlinear.py)
- Labelled anomaly benchmark on NAB realKnownCause (experiments/anomaly_benchmark.py)
- CPU full-data grid (configs/cpu_full.yaml, scripts/run_cpu_grid.sh), GPU grids
  (configs/midsem.yaml, configs/extended.yaml via scripts/kaggle_run.sh / colab_run.sh)
- Product framing in docs/product.md, consolidated results in docs/results.md
- Router fixes approved by the user on 2026-12-05: `wavelet_calibrated` and `wavelet_prior`
  (sage/models/sage_ts.py; configs/router_fix.yaml). Training happens on Colab only, never locally.
- Session handoff: docs/HANDOFF.md (read it first).
- Approved by the user on 2026-12-05 (second session), after the 3-seed results showed no SAGE-TS gain
  and every deep model peaking on validation at epoch 0-1:
  (a) a training-protocol sweep applied identically to ALL models (lr x dropout), the protocol chosen
      by validation MSE averaged over all models, never by test;
  (b) SAGE-TS design changes, each with an ablation: a DLinear-style linear skip path (with a
      Transformer + linear control), a parameter-matched SAGE-TS size, and a load-balancing router
      loss (router `learned_balanced`) in place of the entropy term.
  The final SAGE-TS variant is chosen on dev-set validation only; ETTm1 is the untouched held-out
  dataset. Results are reported as they come out, even if SAGE-TS does not win.

Hard rules:
1. Never fit scalers on val/test. Never let horizon values reach the burstiness
   module or the model input (no leakage).
2. Report metrics on the normalised scale (standard ETT protocol), MSE and MAE.
3. All randomness seeded (python, numpy, torch). Same data split code for all models.
4. CPU-first: every script accepts --device {auto,cpu,cuda}. There must be a
   configs/tiny.yaml that runs end-to-end on CPU in under 2 minutes.
5. Use `mambapy` (pure PyTorch) for Mamba. Do NOT use mamba-ssm. Before using
   mambapy, read the installed source to confirm class names and signatures
   (MambaConfig, MambaBlock) instead of assuming them.
6. Every module gets type hints, a docstring, and a test in tests/. Run pytest
   before saying a task is done, and show me the output.
7. Do not add dependencies beyond: torch, numpy, pandas, scikit-learn, matplotlib,
   pyyaml, tqdm, pytest, mambapy, streamlit. Ask first for anything else.
8. If a spec is ambiguous or you must deviate, stop and ask. Do not silently
   change the design.
9. Small, focused commits. Do not modify tests to make them pass without telling me.
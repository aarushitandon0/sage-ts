# Demo script (6 steps, ~4 minutes)

Run offline on CPU: `streamlit run app/streamlit_app.py`. Screen-record the same walk-through as a fallback
(e.g. Win+G or OBS) and keep the video next to the slides.

Window starts below are for the exported sample (ETTh1 test rows, channel OT). **Re-check them after you
re-export with the final Kaggle checkpoint** (`scripts/export_demo_assets.py`), since the gates depend on the model.

1. **Orient (20 s).** Open the app. Read the sidebar box: each patch is mixed between a Mamba expert (g near 0)
   and a Transformer expert (g near 1); the gate is driven by a wavelet burstiness score of the input only.
2. **Calm window (40 s).** Channel OT, window start 132 (calmest in the sample). Show the smooth input, the low
   burstiness strip and (with the final model) mostly low gates. Forecast vs truth: all models track well.
3. **Bursty window (40 s).** Move the slider to 268 (burstiness peak, score about 10). Point at the burstiness
   strip lighting up around the jump and at the gate strips per layer. State honestly how well the gates
   line up with the burst for the model you are showing.
4. **Compare models (40 s).** Tick "Show baselines"; compare SAGE-TS, Mamba-only and Transformer-only against truth
   and read the window MSE/MAE table (normalised scale, one window, so anecdotal, not a result).
5. **Anomaly flag (40 s).** Drag the threshold slider from the default (train 99th percentile) down and up;
   flagged red points on the input appear/disappear. Say clearly: qualitative demo, no anomaly labels.
6. **Bring your own data (40 s).** Choose "Upload CSV" and upload a valid ETT-format file to show it works, then
   upload a file with a missing column or fewer than 96 rows to show the clear error message.
   Close with the results table (`results/tables.md`).

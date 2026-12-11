# Application plan: SAGE Energy Monitor

This page records what the application part needs, what was added, and the next frontend steps.
The research code and the original demo page (`app/streamlit_app.py`) are unchanged.

## 1. What the repository already has

- A complete, tested research pipeline (`sage/`, `experiments/`, `scripts/`, 194 tests).
- The validation-selected Stage B ETTh1 SAGE-TS checkpoint (`learned_balanced` router, linear skip
  path, parameter-matched; L = 96, H = 96) plus same-protocol Mamba and Transformer baselines,
  exported to `app/assets/`.
- A single-window Streamlit demo: forecast, burstiness strip, gate strips, threshold slider.
- The same causal burstiness score as a label-free alarm, validated on NAB.

What it does not have: a product-style dashboard with consumption reports, alarm events,
energy-wastage indicators, multi-channel CSV ingestion or a path to the UCI Electricity Load
Diagrams data.

## 2. What was added (backend and product dashboard)

| File | Purpose |
|---|---|
| `app/energy_core.py` | CSV ingestion, window forecasts, causal alarm events, consumption report, wastage indicators. No Streamlit, so it is unit tested. |
| `app/energy_plots.py` | Figures for the dashboard (series + alarms, forecast, gates, daily totals, hourly profile). |
| `app/dashboard.py` | Product-style Streamlit page: light theme, fleet table with status chips, click-to-focus, six tabs (Trend, Forecast, Alerts, Consumption, Wastage, Method). |
| `.streamlit/config.toml` | Light and dark themes with a teal accent. The app menu (⋮ → Theme) switches between them. |
| `scripts/prepare_uci_electricity.py` | Converts the UCI `LD2011_2014.txt` file into a dashboard-ready CSV (15-minute or hourly kWh). |
| `app/assets/electricity_sample.csv` | 960 hours (40 days) of real hourly consumption for four clients from the 321-client electricity benchmark, used as the positive-value demo sample. |
| `tests/test_energy_core.py` | Tests for ingestion errors, period inference, alarms, reports, wastage and no-horizon-leakage. |

The original demo files are untouched. Both pages share the same exported checkpoints.

## 3. Architecture

One Streamlit process, offline, CPU only:

```
sample ETTh1 / sample electricity / uploaded CSV
        |
        v
app/energy_core.py  --->  forecast (SAGE-TS + baselines, RevIN inside the model)
        |            --->  causal wavelet alarm (sage.utils.anomaly)
        |            --->  consumption totals / hourly profile
        |            --->  wastage indicators
        v
app/dashboard.py  (Streamlit page, figures from app/energy_plots.py)
```

The page opens with a fleet overview: one row per channel, a sparkline, mean, peak, alarm
count, wastage score and a status chip. Click a row (or use the focus selector) to drive the
charts and tabs below. Each row uses its own alarm threshold; the slider applies to the focused
asset only.

The theme switch is in the app menu (⋮ → Theme): System, Light or Dark. The page reads the active
theme and builds the cards, table borders, tabs and charts from the matching palette. The layout
gives the hero enough top padding to clear Streamlit's fixed toolbar, so the header is never cut.

Run it with:

```
.venv\Scripts\python -m streamlit run app/dashboard.py
```

The old demo is still served by `app/streamlit_app.py`.

## 4. Definitions used by the dashboard

- **Alarm.** Score above a threshold; the default threshold is the 99th percentile of the
  leading calibration period (15% of the series, at least 2 x lookback steps). That period is
  used for calibration only and is not scored. Crossings within one day form one event.
- **Fleet status.** `Alert` if the asset has at least one alarm event, else `Watch` if wastage
  is medium or high, else `Normal`. The status strip at the top counts the assets.
- **Consumption report.** Sum, mean and peak per day (week or month for coarse data), plus the
  mean by hour of day for weekdays and weekends.
- **Wastage score.** Mean of three ratios mapped to [0, 1]:
  off-hours load / working-hours load, base load / mean load, peak / mean load.
  Working hours are Monday-Friday 08:00-19:00. It is a descriptive heuristic, not a measured
  saving. The off-hours excess is the load above the 5th percentile outside working hours.
  A series with negative values gets no score (`not available`), because the ratios need a
  non-negative consumption series. The ETTh1 sample is such a series; the electricity sample is not.

## 5. Honest limits (state these in the viva)

1. The bundled checkpoint is trained on **ETTh1**, not on a building meter. Channel independence
   and RevIN let it run on any series, but forecast accuracy on uploaded data is not validated.
   The selected router did not improve held-out ETTm1 results over Transformer-only, and its gates
   do not consistently track burstiness; do not present them as a validated explanation.
2. The ETTh1 sample is transformer load and oil temperature, not kWh. The consumption tab works
   on it, but the wastage tab correctly says `not available` because the values are signed. Use
   the electricity sample or an uploaded meter CSV for the wastage demo.
3. One window of raw-unit error is anecdotal. The project's benchmark numbers stay in
   `docs/results.md` on the normalised scale.
4. UCI data must be downloaded and converted locally; it is not committed. Training a checkpoint
   on electricity is a Colab job, not a local one.

## 6. Screenshots

Retaken on 2026-12-12 after the dashboard redesign (electricity sample, burst-aware router). They are
illustrative dashboard screens, not forecasting evidence.

Fleet overview, light theme (portfolio header, feature overview, fleet table, KPI cards):

![Fleet overview, light](app_dashboard_light.png)

Fleet overview, dark theme:

![Fleet overview, dark](app_dashboard_dark.png)

Selected site trend and alarm events, light theme:

![Trend, light](app_dashboard_light_trend.png)

Selected site trend and alarm events, dark theme:

![Trend, dark](app_dashboard_dark_trend.png)

Action Center (ranked actions with estimated savings) and Hybrid Engine (architecture, routing timeline,
gate vs burstiness, backtest leaderboard):

![Action Center](app_dashboard_action.png)

![Hybrid Engine](app_dashboard_hybrid.png)

## 7. Next frontend steps

1. **UCI raw import**: the converter exists, but the demo sample comes from the 321-client
   benchmark. Convert one UCI client and add it as a named sample.
2. **Electricity checkpoint (Colab)**: train SAGE-TS on the electricity split, export it with
   `scripts/export_demo_assets.py`-style metadata, and add a checkpoint selector.
3. **Report polish**: PDF/CSV export, units from a config file, and a dated "top 5 assets by
   risk" summary.
4. **Alert tuning**: expose the calibration quantile, so an operator can trade fewer alarms for
   recall without editing code.
5. **Optional API**: only if the project needs one; it adds a dependency outside the approved
   list, so ask first.

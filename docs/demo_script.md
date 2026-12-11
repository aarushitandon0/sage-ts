# Demo script (about 5 minutes)

Main demo: the product dashboard, `streamlit run app/dashboard.py`. It runs offline on a CPU laptop.
Screen-record the walk-through as a fallback (Win+G or OBS) and keep the video next to the slides.
The research demo (`streamlit run app/streamlit_app.py`, single-window gates) is optional, for model questions.

The story: **a facility manager opens the dashboard and, within a minute, knows what the energy costs,
what went wrong, and what to do first, with a rupee value on each action.**

1. **The problem (20 s).** "Colleges, offices and small businesses see one number: the monthly bill. They
   don't know when energy is wasted, which machine is misbehaving, or what next week will cost."
2. **Fleet overview (40 s).** The app opens on the real electricity sample (4 metered sites, 40 days of hourly
   kWh from the UCI Electricity Load Diagrams). Point at the status pills, the per-site sparkline, the
   **Monthly bill (₹)** column and the status of each site (Alert / Watch / Normal). Click the site with the most alarms.
3. **Money cards (30 s).** Read the top row: bill this period, projected monthly bill, **avoidable cost per
   month**, carbon, and the forecast cost of the next 96 hours. Change the tariff in the sidebar (for
   example ₹8 → ₹10) and show every figure update.
4. **Action Center (60 s), the core of the demo.** Read two or three cards aloud, for example "Unusual surge
   after hours: 3.9× the usual for a Tuesday at 07:00, extra energy 1.4 MWh (≈ ₹11k) → check for HVAC or
   machines left on". Then the night-load card with its monthly saving. Click **Download energy report** and
   open the Markdown: this is what goes to the finance or estates office.
4b. **Hybrid Engine (75 s), the research core.** Open the Hybrid Engine tab. Walk the architecture strip
   (patches → wavelet burstiness → router → Mamba ⇅ Transformer → forecast). Point at the routing timeline:
   calm stretches are blue (Mamba), start-ups, surges and shutdowns turn orange (Transformer). Read the
   correlation card (about +0.99 with the burst-aware router). Switch the sidebar router to
   "Validation-selected" and show the scatter flatten (corr near 0 or negative): "a free learned gate
   does not discover burstiness on its own; anchoring it to the wavelet score does". Finish on the
   leaderboard: every deep model beats the "repeat last day" reference; the SAGE-TS models are within about
   a point of Transformer-only, and it also gives the routing view and the alarm.
5. **Why the alerts can be trusted (40 s).** Alerts tab: the causal burstiness score with its threshold and the
   event table. Say: "This score uses only past data. On the labelled NAB benchmark it had the best event F1 and
   about 30% fewer false alarms than a rolling z-score. Fewer false alarms means staff keep reading the alerts."
6. **Forecast (40 s).** Forecast tab: the outlook chart with its P10–P90 band (from the model's own backtest
   errors on this site). Set a contracted demand limit in the sidebar (e.g. 300 for client_009) and show the
   red breach points plus the new "Forecast breaches the contracted demand" card in the Action Center. Then the
   outlook figures for the next 96 hours (energy, ₹, CO₂, peak time) and the
   advice to move flexible loads away from the peak. Then slide to a past window to compare SAGE-TS,
   Mamba-only and Transformer-only with what actually happened (one window: anecdotal).
7. **Wastage and consumption (30 s).** Wastage tab: the off-hours, base-load and peak indicators behind the
   action cards. Consumption tab: daily totals, weekday vs weekend hourly profile, CSV download.
8. **Bring your own meter (30 s).** Upload a meter CSV (date + one column per meter). Choose "kWh per reading"
   or "kW (average power)" in the sidebar. Upload a broken file to show the clear error message.

Honest lines to keep ready:
- Forecast accuracy: SAGE-TS ties a strong Transformer within seed noise (`docs/results.md`); its advantage
  in the product is the burstiness signal that powers the alerts, plus the per-patch gates for inspection.
- The bundled forecast checkpoint was trained on ETTh1 and is applied to meter data without retraining.
- Savings are estimates under stated assumptions (25% of off-hours load above base is avoidable; base load
  can drop 10%), meant to rank work, not measured savings.

Close with the results summary in `docs/results.md` (sections 1 and 5).

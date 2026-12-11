# SAGE-TS as a product: what it is for, who would pay for it, and how to explain it

This page answers one question: *"Mamba + Transformer for time series... but for what, exactly?"*

---

## 1. The one-sentence version

**SAGE-TS is a prototype forecaster for machine and business signals with occasional bursts. Its
causal burstiness score can flag unusual changes, while its per-patch gates expose the expert mix;
the selected learned gate is not yet a reliable explanation of burstiness.**

Tagline for slides: **"Forecast the signal. Surface the burst."**

---

## 2. The problem, in plain words

Most real operational signals look like this:

```
calm calm calm calm calm  SPIKE  calm calm calm calm calm calm  SPIKE  calm ...
```

- a transformer's oil temperature that runs flat for weeks, then shoots up when it overloads
- server CPU or request latency that is boring until an incident
- taxi or delivery demand that follows a daily rhythm, except on holidays, storms or concerts
- a factory machine's temperature that is stable until it starts to fail

Two things matter to the people who run these systems:

1. **A good forecast of the normal pattern**, to plan capacity, staff, energy purchases and maintenance.
2. **Not missing the rare spikes**, because the spikes are where the money is lost (outages, failures,
   stock-outs, penalties).

Standard forecasters are trained to minimise average error. Spikes are rare, so a model can get a
good average score while getting every spike wrong. Our synthetic experiment shows exactly this.
The `ref_spike_blind` reference predicts the calm signal perfectly and never predicts a spike, and its
overall error still looks reasonable.

---

## 3. Why two experts? (the Mamba vs Transformer explanation)

Think of two analysts:

| | **Mamba expert** (state space model) | **Transformer expert** (attention) |
|---|---|---|
| How it reads history | Reads left to right and keeps a running summary in memory, like a person taking notes | Puts every part of the history side by side and compares each part with every other part |
| Good at | Smooth trends, daily/weekly rhythms, long calm stretches | Finding "this spike looks like the one 450 steps ago", copying the exact shape of a past event |
| Weakness | The running summary smooths things out, so a one-step spike gets blurred away | Cost grows with the square of the history length; wasteful on long calm data |
| Cost | Linear in length (cheap) | Quadratic in length (expensive) |

**SAGE-TS uses both, and lets the data decide which one handles each piece.**

1. The input history is cut into patches (16 steps each).
2. A fixed, cheap **wavelet burstiness score** measures how "spiky" each patch is. It uses only the
   past, so nothing about the future leaks in.
3. A **gate** sends calm patches mostly to Mamba and bursty patches mostly to the Transformer.
4. The two experts **exchange notes** through cross-attention inside every layer, so the calm context
   and the spike detail are combined.

This is the key difference from earlier hybrid models, which split by *position* (for example
"recent steps go to attention, older steps to the SSM"). SAGE-TS splits by *content*. The
`length_based` router in our ablation is exactly that position rule, kept so the comparison is fair.

### Three by-products that matter for a product

1. **An anomaly alarm with no labels required.** The burstiness score is itself an online anomaly
   detector. On the labelled NAB benchmark it gives the best event F1 and the fewest false alarms of
   the three detectors tested (`results/anomaly/nab_summary.md`).
2. **An explanation.** The gate strip shows, per patch, "this region was treated as a burst".
   An operator can inspect the routing decision, but it is not automatically a faithful explanation
   of forecast changes. The calibrated wavelet router tracks burstiness (correlation +0.87 to +0.99
   on the small real-data grid). In the upgrade grid, the validation-selected learned-balanced router
   has weak or negative burstiness correlation on most datasets and does not establish an accuracy
   gain (`docs/results.md`, sections 3 and 6.2).
3. **One model, two jobs.** Forecasting and alerting share the same input pipeline and the same score,
   which makes them simpler to deploy than two separate systems.

---

## 4. Where it can be used (ranked by how well it fits)

| Rank | Domain | Signal | What the customer does with the forecast | What the alarm prevents | Evidence in this repo |
|---|---|---|---|---|---|
| 1 | **Power grid / transformer health** | load, oil temperature (exactly the ETT data) | plan load, schedule maintenance, avoid overloading | transformer overheating and failure | ETTh1/ETTh2/ETTm1/ETTm2 results; demo app runs on ETTh1 |
| 2 | **Industrial IoT / predictive maintenance** | machine temperature, vibration, pressure | schedule maintenance before failure | unplanned downtime | NAB `machine_temperature_system_failure`: the burstiness alarm fires inside the windows before the catastrophic failure (`nab_examples.png`) |
| 3 | **Cloud / IT operations (AIOps)** | CPU, latency, request rate | autoscaling, capacity planning | outages, SLA penalties, alert fatigue | NAB `ec2_request_latency`, `cpu_utilization_asg_misconfiguration` |
| 4 | **Demand forecasting** (mobility, delivery, retail, energy retail) | orders, rides, footfall | staff, stock and fleet planning | being under-supplied during demand surges | NAB `nyc_taxi` (holiday and storm anomalies) |
| 5 | Finance / FX risk | exchange rates, volumes | hedging, liquidity planning | being caught by sudden moves | Exchange-rate results (note: FX is close to a random walk, so no model beats simple baselines by much) |

**Recommendation:** pitch domain 1 (energy assets) or domain 3 (AIOps). Energy matches the main
benchmark data exactly. AIOps is the easiest market to explain, because everyone understands
"the server went down and nobody saw it coming".

---

## 5. A concrete product concept: "SAGE Monitor"

**User:** an operations engineer at a utility (or an SRE at a software company).

**What they see** (the product dashboard, `app/dashboard.py`, does steps 1 to 6):

1. Upload or stream a sensor CSV (one or many channels).
2. Get a fleet overview: one row per asset with a status chip, sparkline, alarm count and wastage bar.
3. Get the next 96 steps forecast (4 days of hourly data) for the focused asset.
4. See a burstiness heat strip and the flagged steps. An alert fires when the score crosses a
   threshold calibrated on that asset's own history (no labels needed).
5. Inspect the gate strip to see the learned expert mixture. It may not align with burstiness; the
   separate causal wavelet score drives the anomaly flag.
6. Read a consumption report (daily totals, peak, load factor, hourly profile) and descriptive wastage
   indicators (off-hours load, base load, peakiness).
7. (Roadmap) Get a daily ranked list: "these 5 transformers are most likely to spike this week".

**Value metric you can quote:** at the same threshold rule, the wavelet alarm raised about
**30% fewer false alarms per 1,000 steps than a rolling z-score** on NAB (1.78 vs 2.54), with a
higher event F1. Fewer false pages means less alert fatigue, which is the number-one complaint about
monitoring tools.

**Roadmap from research code to product** (none of this needs new modelling research):

| Step | What | Why |
|---|---|---|
| 1 | Fleet dashboard with reports and wastage (`app/dashboard.py`) | done: it reads like a monitoring product, not a single-series demo |
| 2 | Wrap `app/demo_core.py` in a small REST API (`/forecast`, `/score`) | other systems can call it |
| 3 | One model per asset family, fine-tuned per site | channel-independent patching already makes the model reusable across assets |
| 4 | Streaming scorer: the burstiness score is causal and costs one fixed convolution per step | real-time alarms on cheap hardware |
| 5 | Alert routing (email/Slack) with the gate strip attached as an explanation image | trust and adoption |
| 6 | Feedback loop: the operator marks each alarm as real or false, and the threshold re-tunes | gets better per customer |

---

## 6. How to explain it in an interview or viva (60 seconds)

> "Real-world signals like power-grid loads or server metrics are usually calm, with occasional
> bursts. SAGE-TS combines Mamba and Transformer experts with per-patch gates, and computes a causal
> wavelet burstiness score from the lookback. The calibrated wavelet router shows that routing can
> track burstiness, but the development-selected learned-balanced router does not consistently do
> so, and it did not beat Transformer-only on the untouched ETTm1 holdout. The same wavelet score is
> a separate label-free alarm; on NAB it raised fewer false alarms than a rolling z-score. The
> evidence supports a monitoring prototype and a useful anomaly signal, not a forecasting accuracy
> claim or an explanation guarantee."

### Questions to expect, with honest answers

- **"Is it more accurate than PatchTST/DLinear?"** There is no reliable forecasting gain. The variant
  selected on development validation scores 0.374 ± 0.002 MSE on ETTh1 against 0.373 ± 0.002 for
  Transformer-only, and 0.291 ± 0.010 on ETTh2 against 0.292 ± 0.003. Those differences are smaller
  than their paired seed spread. On the untouched ETTm1 holdout, selected SAGE-TS is worse:
  0.325 ± 0.007 against 0.320 ± 0.005. DLinear remains strongest on Exchange (0.081 ± 0.006).
  Earlier results and the verified iTransformer literature comparison are in `docs/results.md`.
  The contribution is the benchmark, routing analysis and anomaly alarm, not an accuracy record.
- **"Does the router learn what you intended?"** The calibrated wavelet router follows burstiness
  mechanically, but the selected load-balanced learned router does not consistently do so: its
  correlations are weak or negative on ETTh1, ETTh2 and Exchange. Even correct routing in the earlier
  wavelet experiments did not yield an average accuracy gain.
- **"Isn't it just a bigger model?"** The upgrade includes a parameter-matched SAGE-TS and a
  parameter-matched random-router control. Their paired test differences change direction across
  datasets and remain within seed spread; there is no evidence that the learned router beats random.
  The parameter-matched versus full-size selected-router comparison is similarly inconclusive.
- **"Why wavelets?"** They are cheap and causal, need no training, and measure local change at several
  time scales at once, which is the definition of a burst.
- **"Can the alarm replace a real anomaly detector?"** It is a strong label-free baseline, not a
  complete solution. Precision on NAB is about 0.18 for every detector, because NAB's windows are
  wide and its anomalies are subtle.

---

## 7. What would make the product claim stronger (future work)

1. The full-size grids (`configs/midsem.yaml` and `configs/midsem_routers.yaml`) are being run with
   the validation-selected training protocol; see `docs/results.md` for the upgrade experiment and
   the final full-size results when available.
2. A forecasting benchmark that is actually bursty (the ETT test periods are mostly calm), where
   content routing has a real chance to matter.
3. Add a **model-based alarm**: forecast residual × burstiness. The forecaster may then catch slow
   failures that the score alone misses.
4. The completed parameter-matched upgrade comparison did not show a reliable SAGE-TS gain; a larger
   or better-targeted study would be needed before making a capacity-related product claim.
5. A case study on one real asset (for example a public building's or a campus's energy meter).

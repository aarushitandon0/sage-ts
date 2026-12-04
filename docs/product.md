# SAGE-TS as a product: what it is for, who would pay for it, and how to explain it

This page answers one question: *"Mamba + Transformer for time series... but for what, exactly?"*

---

## 1. The one-sentence version

**SAGE-TS forecasts machine and business signals that are calm most of the time but sometimes spike,
and it tells you when a spike is happening and which part of its model handled it.**

Tagline for slides: **"Forecasts that know when the calm ends."**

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
   An operator can see *why* the forecast changed. This holds for the wavelet router, whose gate
   tracks burstiness (correlation +0.85 to +0.98 on real data), and the demo app uses that router.
   The free learned router does not yet produce a meaningful gate (`docs/results.md`, section 3).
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

**What they see** (the Streamlit demo already does steps 1 to 4 for one asset):

1. Upload or stream a sensor CSV (one or many channels).
2. Get the next 96 steps forecast (4 days of hourly data) for every channel.
3. See a burstiness heat strip and the flagged steps. An alert fires when the score crosses a
   threshold calibrated on that asset's own history (no labels needed).
4. See the gate strip, which shows where the model switched to "burst mode". That is the explanation.
5. (Roadmap) Get a daily ranked list: "these 5 transformers are most likely to spike this week".

**Value metric you can quote:** at the same threshold rule, the wavelet alarm raised about
**30% fewer false alarms per 1,000 steps than a rolling z-score** on NAB (1.78 vs 2.54), with a
higher event F1. Fewer false pages means less alert fatigue, which is the number-one complaint about
monitoring tools.

**Roadmap from research code to product** (none of this needs new modelling research):

| Step | What | Why |
|---|---|---|
| 1 | Wrap `app/demo_core.py` in a small REST API (`/forecast`, `/score`) | other systems can call it |
| 2 | One model per asset family, fine-tuned per site | channel-independent patching already makes the model reusable across assets |
| 3 | Streaming scorer: the burstiness score is causal and costs one fixed convolution per step | real-time alarms on cheap hardware |
| 4 | Alert routing (email/Slack) with the gate strip attached as an explanation image | trust and adoption |
| 5 | Feedback loop: the operator marks each alarm as real or false, and the threshold re-tunes | gets better per customer |

---

## 6. How to explain it in an interview or viva (60 seconds)

> "Real-world signals like power-grid loads or server metrics are calm most of the time and
> spike occasionally, and the spikes are what matter. Mamba-style state space models are fast and
> great at the calm rhythm but blur out short spikes. Transformers can match a spike to similar past
> events but are expensive. My model, SAGE-TS, measures how bursty each part of the input is with a
> cheap wavelet score and routes each patch to the right expert: calm to Mamba, bursty to the
> Transformer, with the two exchanging information in every layer. The same score doubles as a
> label-free anomaly alarm. On the NAB benchmark it gives fewer false alarms than a standard z-score
> detector. A product built on it would be a monitoring tool for energy or IT operations that
> forecasts the normal pattern, warns when the calm is ending, and shows why."

### Questions to expect, with honest answers

- **"Is it more accurate than PatchTST/DLinear?"** No, and say so. Over 3 seeds with a small model,
  the best SAGE-TS router reaches 0.377 ± 0.001 MSE on ETTh1 against 0.378 ± 0.003 for Transformer-only,
  and 0.293 ± 0.005 on ETTh2 against 0.296 ± 0.004. Both gaps are smaller than the seed-to-seed spread.
  On ETTh2 most routers are worse than Transformer-only, and DLinear wins on Exchange-rate. For context,
  the iTransformer paper (ICLR 2024, Table 10, L = 96) reports ETTh1 H = 96 MSE of 0.386 for both
  iTransformer and DLinear, and 0.414 for PatchTST in its setup, so our baselines are in a sensible
  range. The contribution is the benchmark, the routing analysis and the anomaly alarm, not an accuracy
  record.
- **"Does the router learn what you intended?"** The free learned router does not: it collapses onto
  Mamba or inverts the mapping, on synthetic and real data alike. Two fixes do: a wavelet router whose
  threshold is calibrated on train data (about a 50/50 split on ETTh, corr +0.92 to +0.99) and a wavelet
  prior with a learned correction (corr stays at +0.5 or higher after training, in every seed). Correct
  routing did not translate into better average accuracy, which is itself the honest finding.
- **"Isn't it just a bigger model?"** It has about twice the parameters of one expert. The `random`
  router control has the same size, so if a content router beats `random`, the gain comes from routing,
  not from size. On average MSE they are within seed noise of each other. The one place content routing
  shows a consistent edge is ETTh1's bursty test windows (wavelet routers 0.320 against 0.341 for
  random), but that rests on only 72 windows.
- **"Why wavelets?"** They are cheap and causal, need no training, and measure local change at several
  time scales at once, which is the definition of a burst.
- **"Can the alarm replace a real anomaly detector?"** It is a strong label-free baseline, not a
  complete solution. Precision on NAB is about 0.18 for every detector, because NAB's windows are
  wide and its anomalies are subtle.

---

## 7. What would make the product claim stronger (future work)

1. The full-size grids on Colab (`configs/midsem.yaml` and `configs/midsem_routers.yaml`). Seeds 1
   and 2 of the small grid and the router fixes are done (`docs/results.md`).
2. A forecasting benchmark that is actually bursty (the ETT test periods are mostly calm), where
   content routing has a real chance to matter.
3. Add a **model-based alarm**: forecast residual × burstiness. The forecaster may then catch slow
   failures that the score alone misses.
4. A parameter-matched comparison (SAGE-TS at d_model 96 against single experts at d_model 128).
5. A case study on one real asset (for example a public building's or a campus's energy meter).

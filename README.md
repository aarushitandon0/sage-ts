# SAGE-TS

Time series forecaster that routes patches between a Mamba expert (calm segments) and a
Transformer expert (bursty segments) using a wavelet burstiness score computed from the
input window. See `CLAUDE.md` for scope and rules.

## Setup

```bash
py -3.11 -m venv .venv            # or python3.11 -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e .
python scripts/download_data.py   # ETTh1.csv, ETTm1.csv -> data/raw/
pytest
```

## Data

`sage/data/ett.py` uses the standard Informer/Autoformer borders (ETTh1: 12/4/4 months of
hourly rows; ETTm1: same x4). Val/test start `L` rows early so the first target window has a
full lookback. The StandardScaler is fit on train rows only. Metrics are on this scaled space.

`python scripts/count_windows.py` prints window counts (L=96, H=96):

| dataset | train | val | test |
|---|---|---|---|
| ETTh1 | 8449 | 2785 | 2785 |
| ETTm1 | 34369 | 11425 | 11425 |

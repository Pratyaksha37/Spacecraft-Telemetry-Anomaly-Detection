# Spacecraft Telemetry Anomaly Detection

Detect anomalies in NASA SMAP and MSL telemetry using LSTM next-step forecasting, prediction-error scoring, and causal alert thresholds. A Streamlit dashboard compares forecasts, expert labels, detected events, and a rolling statistical baseline.

![Telemetry dashboard](docs/images/dashboard.png)

## Run the dashboard

Use Python 3.11–3.13 from the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/dashboard.py
```

On Windows, activate the environment with `.venv\Scripts\activate`.

The dashboard opens with recorded results for **P-1, S-1, and C-1**. No dataset download or model training is needed to explore the demo. It includes telemetry/forecast overlays, expert and detected event lanes, prediction errors, thresholds, false-positive/false-negative markers, model comparisons, and training curves.

## Train and evaluate

```bash
python -m scripts.download_data
python -m src.training.train
```

Both commands use [configs/default.yaml](configs/default.yaml). The downloader retrieves only the three selected channels from a pinned dataset revision. Each channel trains an independent model; checkpoints and evaluation artifacts are saved under `outputs/telemetry/<channel>/`. Repeating the command resumes valid checkpoints or skips verified completed channels. Use a new `run_id` for a different configuration.

The dashboard detects saved runs automatically. To export their metrics:

```bash
python -m scripts.report --output-root outputs --run-id telemetry --destination outputs/telemetry/report.md
```

## Method

- Chronological training split: 70% fitting, 15% validation, 15% threshold calibration.
- Telemetry scaling fits the fitting partition; command features retain their original order.
- A two-layer LSTM with 80 hidden units uses 250 past observations to forecast the next telemetry value.
- Absolute forecast error is smoothed with EWMA. Entry thresholds combine a calibration quantile with a mean-plus-standard-deviation margin; consecutive-point confirmation and hysteresis form causal alerts.
- A rolling Z-score detector provides a statistical baseline. Point metrics use unchanged labels; events use one-to-one overlapping interval matches.

## Recorded results

| Channel | Mission | LSTM precision | Recall | Point F1 | Event F1 |
|---|---|---:|---:|---:|---:|
| P-1 | SMAP | 58.3% | 1.9% | 0.036 | 0.400 |
| S-1 | SMAP | 65.1% | 64.5% | 0.648 | 0.182 |
| C-1 | MSL | 68.2% | 46.8% | 0.555 | 0.571 |
| **Micro aggregate** | | **65.8%** | **29.7%** | **0.409** | **0.348** |

The aggregate contains **233 false-positive points** and **1,062 missed anomaly points**. The rolling baseline's point F1 is 0.032. These are exploratory results: the detector misses most contextual anomalies in P-1 and is not established as an operational alerting system. The upstream dataset normalization uses test-set extrema; additional local preprocessing and threshold calibration use training data only. The first 250 test points provide forecasting context and are excluded from metrics.

`demo/` contains recorded predictions and metrics, not trained weights. It preserves a measured evaluation with the documented settings; results can vary with software versions and hardware. See [full channel metrics](docs/results.md), [dataset details](docs/dataset.md), and [architecture](docs/architecture.md).

## Project structure

```text
app/          Streamlit dashboard and charts
configs/      Training and detector configuration
data/raw/     Downloaded telemetry (not tracked)
demo/         Recorded three-channel predictions and metrics
src/
  data/       Loading, validation, and preprocessing
  models/     LSTM and rolling baseline
  detection/  Error scoring, smoothing, and alert policy
  evaluation/ Point and event metrics
  training/   Training, checkpoint recovery, and evaluation
scripts/      Dataset download and report export
tests/       Automated checks
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Tests cover chronological splitting, causal windows and alerts, label/event alignment, model checkpoints, training recovery, saved metrics, and dashboard interactions.

## Data attribution

This project uses the public SMAP/MSL anomaly benchmark associated with [Telemanom](https://github.com/khundman/telemanom) and [Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding](https://arxiv.org/abs/1802.04431). Dataset files are obtained from the [Telemanom dataset mirror](https://huggingface.co/datasets/appleparan/telemanom) at the revision recorded in the configuration. Raw datasets and trained checkpoints are excluded from Git.

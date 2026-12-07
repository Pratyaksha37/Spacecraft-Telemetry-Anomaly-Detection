# Spacecraft Telemetry Anomaly Detection (NASA SMAP / MSL)

Window-level anomaly detection on the NASA SMAP & MSL spacecraft telemetry benchmark
([Kaggle: patrickfleith/nasa-anomaly-detection-dataset-smap-msl](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)),
built from scratch and benchmarked against the
[StratoHack TCoC notebook](https://www.kaggle.com/code/chatrapal/stratohack-tcoc-spacecraft-sys-anomaly-detection).

![Evaluation protocols](results/protocol_comparison.png)

## Headline results

| | Notebook (Random Forest, 9 features) | This project (HistGB, 39 features) |
|---|---:|---:|
| F1, notebook's random window split | 0.715 (published) / 0.720 (reproduced) | **0.877** |
| F1, unseen channels (leakage-free) | 0.274 | **0.582** |
| PR-AUC, unseen channels | 0.288 | **0.617** |
| Expert anomalies caught, unseen channels | 97/104 with 1,276 false alarms | **92/104 with 261 false alarms** |

The notebook splits *overlapping* windows at random, so 96% of its test windows share
samples with a training window. Its 0.715 F1 drops to 0.274 when the model has to
work on sensors it has not seen. The leakage-free protocol is the one that matters; full
tables are in [results/RESULTS.md](results/RESULTS.md).

## Dashboard

```bash
streamlit run streamlit_app.py
```

There are four tabs:
- **Overview**: headline metrics against the notebook under both protocols.
- **Channel explorer**: any of the 81 channels, with telemetry, expert labels, alarms and the anomaly probability. A custom threshold slider updates every metric.
- **Model comparison**: tables for all models.
- **Features & data**: feature importance and the cleaning steps.

The dashboard reads only `results/` (under 1 MB), so it runs without the raw dataset.

### Deploy (Streamlit Community Cloud, free)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Click **Create app**, choose this repository, branch `main`, and main file `streamlit_app.py`.
3. Click **Deploy**. Dependencies install from `requirements.txt`, and the app redeploys on every push.

Vercel isn't suitable: Streamlit needs a long-running server with websockets. Hugging Face Spaces, Render and
Railway also work.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.download_data          # ~55 MB, 82 train + 82 test arrays + labels
python -m src.spacecraft_ad.experiment   # ~2 min on a laptop CPU; writes results/ and the dashboard bundle
pytest -q
```

If you already downloaded the Kaggle zip: `python -m scripts.download_data --from-dir <unzipped folder>`.
`python -m src.spacecraft_ad.tune` re-runs the hyper-parameter search.

## Pipeline

1. **Data cleaning** (`src/spacecraft_ad/data.py`). Parses label strings, merges the duplicated
   **P-2** label rows (two conflicting annotations; the notebook used both copies), clips and merges intervals,
   validates lengths and finiteness, and flags 16 channels whose training telemetry is flat.
2. **Windowing.** Uses the notebook's settings (50 steps, stride 25, overlap rule) so results are comparable.
3. **Features** (`features.py`): the notebook's 9 statistics, plus 30 features that compare each window with
   the channel's own anomaly-free **training** file: z-scores against the nominal level, out-of-envelope and
   novel-value fractions, a per-channel ridge AR(10) forecaster's residuals, distance to the nearest nominal
   window, command-activity ratio, and causal context (lags, running max, expanding median/MAD of the stream).
   All features are causal: they use only the current and past samples.
4. **Models** (`models.py`): logistic regression, Random Forest (notebook settings), Extra Trees,
   and HistGradientBoosting (tuned). A label-free nearest-neighbour detector serves as a reference.
5. **Evaluation** (`experiment.py`, `metrics.py`):
   * The notebook protocol (random stratified 80/20 split), reproduced exactly for comparison.
   * Leave-channels-out 5-fold GroupKFold. The decision threshold is tuned on inner folds of the training channels.
   * Window metrics (accuracy, precision, recall, F1, ROC-AUC, PR-AUC) and event metrics
     (anomalies caught, false-alarm runs, event F1).

## Layout

```text
scripts/download_data.py     dataset download (pinned mirror of the Kaggle/Telemanom files)
src/spacecraft_ad/
  data.py                    loading, cleaning, windowing, labels
  features.py                notebook features + nominal-relative features
  models.py                  model zoo and tuned parameters
  metrics.py                 window and event metrics
  experiment.py              every experiment -> results/
  tune.py                    grouped random search
  report.py                  RESULTS.md and figures
  export.py                  data bundle for the dashboard (results/app/)
streamlit_app.py             Streamlit dashboard
tests/                       unit tests (labels, windows, causality, metrics)
results/                     metrics.json, RESULTS.md, tuning.json, figures
```

## Limitations

* The window labels follow the notebook's rule: a window counts as anomalous if it touches an interval.
* MSL is harder than SMAP (F1 0.36 vs 0.62). MSL has only 27 channels, and its sensors differ more from one another.
* The dataset's telemetry was min-max scaled by its authors using the full series, so a small amount of
  test-set information is built into the raw values. This affects every method equally.
* The hyper-parameter search used the same channel folds that are reported. The gain over the defaults was small
  (PR-AUC 0.609 → 0.617), so the optimism this adds is small too.

Data: Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, KDD 2018.

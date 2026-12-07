# Spacecraft Telemetry Anomaly Detection

Anomaly detection on NASA SMAP and MSL spacecraft telemetry with expert-labeled anomaly intervals.
The pipeline covers data cleaning, causal feature engineering, gradient-boosted classification and an
interactive Streamlit dashboard. It is evaluated on all 81 channels of the benchmark.

## Results

Comparison with the [StratoHack TCoC reference notebook](https://www.kaggle.com/code/chatrapal/stratohack-tcoc-spacecraft-sys-anomaly-detection),
using its evaluation protocol (random stratified 80/20 split of 50-step windows):

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Reference notebook (Random Forest, 9 features) | 93.5% | 90.0% | 59.3% | 0.715 |
| **This work (Random Forest, 39 features)** | **97.1%** | **95.4%** | **83.0%** | **0.888** |

Generalization to unseen sensors (5-fold leave-channels-out cross-validation):

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Reference notebook method | 68.9% | 20.1% | 42.9% | 0.274 |
| **This work (Gradient Boosting, 39 features)** | **88.9%** | **60.2%** | **56.3%** | **0.582** |

In the random split, 96% of test windows overlap a training window from the same channel, which inflates scores.
The leave-channels-out protocol removes this leakage and measures performance on telemetry the model has never seen.
On that protocol the model detects 92 of 104 expert-labeled anomalies with 261 false alarms; the reference
method has 1,276 false alarms.

![F1 under both evaluation protocols](results/protocol_comparison.png)

Full results, including ROC-AUC, PR-AUC, event-level metrics and a per-spacecraft breakdown, are in
[results/RESULTS.md](results/RESULTS.md).

## Dataset

[NASA SMAP & MSL Anomaly Detection Dataset](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)
(Hundman et al., KDD 2018): 81 telemetry channels (54 SMAP, 27 MSL), each with an anomaly-free training
series, a test series, and 104 expert-labeled anomaly intervals. Column 0 of each array is the telemetry
value; the remaining columns are one-hot encoded commands.

## Method

**Data cleaning**
- Merged the duplicated P-2 label entry (two conflicting annotations) into a single interval set.
- Parsed, clipped and merged anomaly intervals; validated array lengths and values.
- Applied a variance floor to the 16 channels with constant training telemetry.

**Feature engineering** (50-step windows, stride 25)
- 9 window statistics: mean, standard deviation, min, max, range, skewness, kurtosis, energy, zero crossings.
- 30 features measured against each channel's own nominal training data:
  - deviation of the window level from the channel's normal range
  - out-of-range and novel-state fractions
  - residuals of a per-channel autoregressive forecaster
  - distance to the nearest nominal window
  - command activity
  - context from recent windows

All features are causal: they use only current and past observations.

**Models**
- Logistic Regression, Random Forest, Extra Trees and Histogram Gradient Boosting, with class weighting for
  the 14% anomaly rate.
- Hyperparameters were selected by randomized search scored on held-out channels.
- The decision threshold is tuned on the training channels only.

**Evaluation**
- Window-level accuracy, precision, recall, F1, ROC-AUC and PR-AUC.
- Event-level detection rate and false-alarm count.

![Feature importance](results/feature_importance.png)

## Getting Started

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the data, run the experiments and launch the dashboard:

```bash
python -m scripts.download_data
python -m src.spacecraft_ad.experiment
streamlit run streamlit_app.py
```

If you already have the Kaggle archive, pass its folder with `python -m scripts.download_data --from-dir <path>`.
Run the tests with `pytest`.

## Dashboard

The Streamlit dashboard has four tabs:
- **Overview:** headline metrics against the reference notebook.
- **Channel explorer:** each channel's telemetry with expert labels, model alarms and anomaly probability,
  plus an adjustable threshold.
- **Model comparison:** results for every model under both protocols.
- **Features & data:** feature importance and the data-cleaning steps.

## Limitations

- MSL is more difficult than SMAP (F1 0.36 vs 0.62), reflecting fewer and more heterogeneous channels.
- The dataset authors scaled the telemetry using the full series, test data included. This applies equally to
  all methods.

## References

- K. Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, KDD 2018.
- [NASA SMAP & MSL dataset on Kaggle](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)

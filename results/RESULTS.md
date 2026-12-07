# Results

Dataset: 81 channels (54 SMAP + 27 MSL), 104 labeled anomaly intervals, 20,263 windows of 50 steps (stride 25), 13.66% anomalous.

## 1. Notebook protocol (random 80/20 split of windows)

Reproduction of the reference notebook: 20,590 windows, 13.66% anomalous (identical to the notebook). **96.0% of its test windows overlap a training window** of the same channel, so these scores measure memorisation of neighbouring samples, not detection.

| Method | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Notebook as published: Random Forest | 0.935 | 0.900 | 0.593 | 0.715 | 0.889 | - |
| Notebook replica: logreg | 0.586 | 0.159 | 0.472 | 0.238 | 0.582 | 0.201 |
| Notebook replica: random_forest | 0.927 | 0.759 | 0.684 | 0.720 | 0.902 | 0.765 |
| Notebook replica: hist_gb | 0.897 | 0.606 | 0.705 | 0.652 | 0.893 | 0.750 |
| Cleaned data, notebook features: random_forest | 0.921 | 0.727 | 0.670 | 0.697 | 0.899 | 0.741 |
| Cleaned data, 39 features: random_forest | 0.971 | 0.954 | 0.830 | 0.888 | 0.968 | 0.922 |
| Cleaned data, 39 features: extra_trees | 0.969 | 0.942 | 0.827 | 0.881 | 0.966 | 0.922 |
| Cleaned data, 39 features: hist_gb | 0.967 | 0.902 | 0.852 | 0.877 | 0.969 | 0.928 |

## 2. Leakage-free protocol (leave channels out, 5-fold GroupKFold)

Every window is scored by a model trained on *other* channels; thresholds are tuned on inner folds of the training channels only. Event columns: expert anomalies hit by at least one alarm, alarms (runs of flagged windows) that touch no anomaly, and event-level F1.

| Method | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Events found | False alarms | Event F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| notebook RF, 9 features, thr 0.5 | 0.689 | 0.201 | 0.429 | 0.274 | 0.645 | 0.288 | 97/104 | 1276 | 0.305 |
| logreg, all features, tuned thr | 0.853 | 0.464 | 0.485 | 0.474 | 0.788 | 0.473 | 79/104 | 413 | 0.346 |
| random_forest, all features, tuned thr | 0.878 | 0.553 | 0.548 | 0.551 | 0.857 | 0.522 | 92/104 | 208 | 0.607 |
| extra_trees, all features, tuned thr | 0.846 | 0.444 | 0.505 | 0.473 | 0.819 | 0.444 | 90/104 | 296 | 0.475 |
| hist_gb, all features, tuned thr | 0.889 | 0.602 | 0.563 | 0.582 | 0.851 | 0.617 | 92/104 | 261 | 0.578 |
| unsupervised NN-distance (no labels) | 0.811 | 0.349 | 0.446 | 0.392 | 0.699 | 0.299 | 75/104 | 298 | 0.434 |

### Best model by spacecraft

| Method | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Events found | False alarms | Event F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SMAP | 0.898 | 0.638 | 0.600 | 0.618 | 0.867 | 0.661 | 62/68 | 204 | 0.585 |
| MSL | 0.835 | 0.374 | 0.338 | 0.355 | 0.745 | 0.306 | 30/36 | 57 | 0.562 |

## Figures

![protocols](protocol_comparison.png)

![models](model_comparison.png)

![importance](feature_importance.png)

![examples](example_channels.png)

Runtime: 138.1 s on CPU.

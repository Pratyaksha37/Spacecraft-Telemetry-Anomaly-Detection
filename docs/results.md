# Telemetry detection results

| Channel | Detector | Precision | Recall | Point F1 | Event precision | Event recall | Event F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| P-1 | BASELINE | 0.139 | 0.007 | 0.013 | 0.154 | 0.667 | 0.250 |
| P-1 | LSTM | 0.583 | 0.019 | 0.036 | 0.500 | 0.333 | 0.400 |
| S-1 | BASELINE | 0.076 | 0.056 | 0.064 | 0.003 | 1.000 | 0.006 |
| S-1 | LSTM | 0.651 | 0.645 | 0.648 | 0.100 | 1.000 | 0.182 |
| C-1 | BASELINE | 0.014 | 0.006 | 0.009 | 0.200 | 0.500 | 0.286 |
| C-1 | LSTM | 0.682 | 0.468 | 0.555 | 0.400 | 1.000 | 0.571 |

Point metrics use original labels without point adjustment. Events use one-to-one overlapping intervals.
The initial forecasting context is excluded from evaluation. Thresholds are calibrated on training data.

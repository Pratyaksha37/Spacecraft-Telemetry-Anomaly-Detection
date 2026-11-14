# Dataset

The project uses three channels from the NASA SMAP/MSL telemetry anomaly benchmark:

| Channel | Mission | Train observations | Test observations | Input columns |
|---|---|---:|---:|---:|
| P-1 | SMAP | 2,872 | 8,505 | 25 |
| S-1 | SMAP | 2,818 | 7,331 | 25 |
| C-1 | MSL | 2,158 | 2,264 | 55 |

Column zero is telemetry. Remaining columns are command-related features; their arrangement is preserved rather than treated as additional sensor channels. Expert annotations provide inclusive anomaly intervals and point/contextual classes. The three test sequences contain six expert events.

The download script uses mirror revision `2d22e1061be83a88b7b9e48df35163d5147adc9d`, records SHA256 checksums, and verifies cached files before reuse. NumPy arrays are loaded with pickle disabled. Raw data is stored under `data/raw/` and excluded from Git.

Training is split chronologically into fitting, validation, and calibration partitions at 70%, 85%, and 100%. Local telemetry normalization fits only the fitting partition. The supplied benchmark already uses normalization based on test extrema, so the experiment cannot claim a completely leakage-free raw-data preparation process.

The first 250 test observations provide forecasting history and are omitted from metric calculations. Predictions map to unique original observation indices. Test anomaly labels are used only to evaluate the completed prediction masks, not to fit models or calibrate numeric thresholds.

Three channels provide an engineering demonstration, not a representative generalization estimate for the entire benchmark. The recorded results include weak contextual detection and substantial missed anomalies; see `results.md`.

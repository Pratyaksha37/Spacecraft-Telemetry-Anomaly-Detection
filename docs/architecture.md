# Architecture

Each telemetry channel has an independent LSTM. The loader validates array dimensions, finite values, feature consistency, and inclusive anomaly intervals. A scaler fits the first chronological training partition; sequence windows contain only observations preceding their target.

The model has two 80-unit LSTM layers, dropout 0.3, and a linear output head. Adam minimizes next-step MSE. Validation loss selects the best checkpoint and controls early stopping. Epoch checkpoints store weights, optimizer state, and random-generator state so interrupted training can resume.

At evaluation, the best checkpoint is loaded explicitly. The final training partition supplies calibration errors. Absolute error is smoothed with EWMA span 30, and the entry threshold is the larger of q99.5 and mean + 3 standard deviations. Three consecutive exceedances trigger an alert. The release threshold lies 60% of the distance from the calibration mean to the entry threshold; five consecutive low scores end the alert. Confirmation is never backfilled.

A causal 250-point rolling mean/std detector provides the baseline, with its threshold calibrated on the same held-out training partition. Both detectors use the same test coverage and labels.

Point metrics count individual observations without point adjustment. Event evaluation performs one-to-one matches between overlapping inclusive intervals. One prediction spanning multiple expert events can match only one event. Micro metrics sum confusion counts across channels; macro F1 averages channel F1 values.

Each saved channel directory contains checkpoint files, scaler/configuration, histories, predictions, metadata, and metrics. Input/source/configuration fingerprints reject incompatible checkpoint reuse. Prediction checksums and alignment checks protect dashboard loading. The dashboard reads saved artifacts and never starts training.

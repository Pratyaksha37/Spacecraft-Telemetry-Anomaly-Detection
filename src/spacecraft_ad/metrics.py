"""Window-level and event-level metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from .data import WINDOW


def window_metrics(y: np.ndarray, prob: np.ndarray, threshold: float = 0.5, pred: np.ndarray | None = None) -> dict:
    pred = (prob >= threshold).astype(int) if pred is None else pred
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
    }


def best_f1_threshold(y: np.ndarray, prob: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y, prob)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[np.argmax(f1[:-1])])


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [i, j] of consecutive True values."""
    idx = np.flatnonzero(flags)
    if not len(idx):
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return list(zip(starts, ends))


def event_metrics(df: pd.DataFrame, pred: np.ndarray) -> dict:
    """Operator-level view.

    * event recall: share of expert-labeled anomaly intervals hit by at least one alarm window.
    * alarm precision: share of alarms (runs of consecutive flagged windows) that touch a real anomaly.
    """
    from .data import load_labels
    intervals = load_labels().set_index("chan_id")["intervals"]
    detected = total = true_alarms = alarms = 0
    for chan, idx in df.groupby("chan_id", sort=False).indices.items():
        starts = df["window_start"].to_numpy()[idx]
        flags = pred[idx].astype(bool)
        labels = df["label"].to_numpy()[idx].astype(bool)
        for a, b in intervals[chan]:
            total += 1
            hit = ~((starts + WINDOW < a) | (starts > b))
            detected += bool((hit & flags).any())
        for i, j in _runs(flags):
            alarms += 1
            true_alarms += bool(labels[i:j + 1].any())
    er = detected / total if total else 0.0
    ap = true_alarms / alarms if alarms else 0.0
    return {"events_detected": detected, "events_total": total, "event_recall": er,
            "alarms": alarms, "false_alarms": alarms - true_alarms, "alarm_precision": ap,
            "event_f1": 2 * er * ap / (er + ap) if er + ap else 0.0}

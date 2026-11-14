import numpy as np
from .event_evaluation import event_counts, mask_to_intervals


def rates(counts: dict) -> dict:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {**counts, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def labels_from_intervals(length: int, intervals: list) -> np.ndarray:
    from src.data.validation import validate_intervals
    mask = np.zeros(length, dtype=bool)
    for a, b in validate_intervals(intervals, length):
        mask[a:b + 1] = True
    return mask


def evaluate(truth: np.ndarray, predicted: np.ndarray) -> dict:
    truth, predicted = np.asarray(truth, dtype=bool), np.asarray(predicted, dtype=bool)
    if truth.ndim != 1 or truth.shape != predicted.shape or len(truth) == 0:
        raise ValueError("Evaluation requires aligned nonempty one-dimensional masks")
    point = rates({"tp": int(np.sum(truth & predicted)), "fp": int(np.sum(~truth & predicted)),
                    "fn": int(np.sum(truth & ~predicted)), "tn": int(np.sum(~truth & ~predicted))})
    return {"point": point, "event": rates(event_counts(mask_to_intervals(truth), mask_to_intervals(predicted)))}


def aggregate(results: list[dict]) -> dict:
    """Micro metrics from summed counts; macro F1 weights every channel equally."""
    if not results:
        return {}
    output = {}
    for kind in ["point", "event"]:
        keys = ["tp", "fp", "fn"] + (["tn"] if kind == "point" else [])
        output[kind] = rates({key: sum(item[kind][key] for item in results) for key in keys})
        output[kind]["macro_f1"] = float(np.mean([item[kind]["f1"] for item in results]))
    return output

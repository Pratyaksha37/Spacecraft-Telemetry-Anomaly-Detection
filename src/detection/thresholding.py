import numpy as np


def calibrate_threshold(calibration_scores: np.ndarray, quantile: float = 0.995) -> float:
    """No label argument: calibrate only on a held-out chronological training partition."""
    scores = np.asarray(calibration_scores)
    if scores.ndim != 1 or len(scores) == 0 or not np.isfinite(scores).all() or not 0 < quantile < 1:
        raise ValueError("Invalid calibration scores or quantile")
    return max(float(np.quantile(scores, quantile)), 1e-8)


def detect(scores: np.ndarray, threshold: float) -> np.ndarray:
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Threshold must be positive and finite")
    return np.asarray(scores) > threshold

"""Simple causal hysteresis, with no retrospective filling of detected intervals."""
import numpy as np


def fit_policy(scores: np.ndarray, quantile: float, sigma: float, enter: int,
               release_fraction: float, release_count: int) -> dict:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) < 2 or not np.isfinite(scores).all():
        raise ValueError("Policy calibration requires at least two finite scores")
    if not 0 < quantile < 1 or sigma <= 0 or not 0 < release_fraction <= 1:
        raise ValueError("Invalid policy calibration parameters")
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1 for x in [enter, release_count]):
        raise ValueError("Confirmation counts must be positive integers")
    center = float(scores.mean())
    upper = max(float(np.quantile(scores, quantile)), center + sigma * float(scores.std()), 1e-8)
    lower = center + release_fraction * (upper - center)
    return {"upper": upper, "lower": lower, "enter_count": int(enter), "release_count": int(release_count),
            "calibration_mean": center, "calibration_std": float(scores.std()), "sigma_multiplier": sigma,
            "quantile": quantile, "release_fraction": release_fraction}


def apply_policy(scores: np.ndarray, policy: dict) -> np.ndarray:
    """At time t only scores <=t are available; confirmation delay is NOT backfilled."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Detection requires a finite one-dimensional score sequence")
    upper, lower = policy["upper"], policy["lower"]
    enter, release = policy["enter_count"], policy["release_count"]
    if not 0 <= lower <= upper or not np.isfinite(upper) or min(enter, release) < 1:
        raise ValueError("Invalid alarm policy")
    result = np.zeros(len(scores), dtype=bool)
    active, high_count, low_count = False, 0, 0
    for i, score in enumerate(scores):
        if not active:
            high_count = high_count + 1 if score > upper else 0
            if high_count >= enter:
                active, low_count = True, 0
        else:
            low_count = low_count + 1 if score <= lower else 0
            if low_count >= release:
                active, high_count, low_count = False, 0, 0
        result[i] = active
    return result

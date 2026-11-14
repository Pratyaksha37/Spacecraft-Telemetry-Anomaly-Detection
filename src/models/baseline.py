import numpy as np
import pandas as pd


def rolling_zscore(values: np.ndarray, window: int = 250, std_floor: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Score x[t] against x[t-window:t]; target never enters its own reference window."""
    if window < 2 or std_floor <= 0 or len(values) <= window:
        raise ValueError("Invalid rolling baseline window, floor or sequence length")
    past = pd.Series(values).shift(1).rolling(window, min_periods=window)
    center = past.mean().to_numpy()
    std = past.std(ddof=0).to_numpy()
    score = np.abs(values - center) / np.maximum(std, std_floor)
    return center, score

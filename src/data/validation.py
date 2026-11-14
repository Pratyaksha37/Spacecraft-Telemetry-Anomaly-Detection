import numbers
import numpy as np


def validate_array(array: np.ndarray, context: str) -> None:
    if array.ndim != 2 or min(array.shape) == 0:
        raise ValueError(f"{context}: expected nonempty (timesteps, features), got {array.shape}")
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{context}: numeric real dtype required, got {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError(f"{context}: NaN or infinite values; repair source explicitly")


def validate_intervals(intervals: list, length: int) -> list[list[int]]:
    """Validate inclusive benchmark intervals; sort without silently merging labels."""
    if not isinstance(intervals, list):
        raise ValueError("Anomaly intervals must be a list")
    result = []
    for pair in intervals:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Invalid interval: {pair}")
        if any(isinstance(x, bool) or not isinstance(x, numbers.Integral) for x in pair):
            raise ValueError(f"Interval endpoints must be integers: {pair}")
        a, b = map(int, pair)
        if not 0 <= a <= b < length:
            raise ValueError(f"Interval {pair} outside [0, {length - 1}]")
        result.append([a, b])
    result.sort()
    if any(a[1] >= b[0] for a, b in zip(result, result[1:])):
        raise ValueError("Overlapping or duplicate ground-truth intervals")
    return result

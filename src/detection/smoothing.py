import numpy as np


def ewma(values: np.ndarray, span: int = 30) -> np.ndarray:
    """Causal adjust=False EWMA, initialized at the first observation."""
    values = np.asarray(values, dtype=float)
    if span < 1 or values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("EWMA needs finite nonempty values and positive span")
    result = np.empty_like(values)
    result[0] = values[0]
    alpha = 2 / (span + 1)
    for i in range(1, len(values)):
        result[i] = alpha * values[i] + (1 - alpha) * result[i - 1]
    return result

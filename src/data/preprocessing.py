"""Training-only telemetry scaling; command bits retain their original arrangement."""
from dataclasses import dataclass
import numpy as np


def split_indices(length: int, fit_fraction: float, validation_fraction: float, window: int) -> tuple[int, int]:
    fit_end = int(length * fit_fraction)
    validation_end = int(length * (fit_fraction + validation_fraction))
    if fit_end <= window or validation_end <= fit_end or length <= validation_end:
        raise ValueError("Sequence too short for fit, validation and calibration partitions")
    return fit_end, validation_end


@dataclass
class TelemetryScaler:
    column: int = 0
    mean: float = 0.0
    scale: float = 1.0

    def fit(self, fitting: np.ndarray):
        if not 0 <= self.column < fitting.shape[1]:
            raise ValueError("Telemetry column outside input feature range")
        self.mean = float(np.mean(fitting[:, self.column], dtype=np.float64))
        self.scale = max(float(np.std(fitting[:, self.column], dtype=np.float64)), 1e-6)
        return self

    def transform(self, array: np.ndarray, include_commands: bool = True) -> np.ndarray:
        result = np.array(array if include_commands else array[:, [self.column]], dtype=np.float32, copy=True)
        target = self.column if include_commands else 0
        result[:, target] = (result[:, target] - self.mean) / self.scale
        return result

    def inverse_target(self, values: np.ndarray) -> np.ndarray:
        return values * self.scale + self.mean

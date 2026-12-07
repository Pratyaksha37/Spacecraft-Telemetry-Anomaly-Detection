"""Loading, cleaning and windowing of the SMAP/MSL telemetry benchmark."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"

# Same windowing as the reference Kaggle notebook so results are comparable.
WINDOW = 50
STEP = 25


def merge_intervals(intervals: list[list[int]]) -> list[tuple[int, int]]:
    """Sort and merge overlapping / touching inclusive intervals."""
    merged: list[list[int]] = []
    for start, end in sorted((int(a), int(b)) for a, b in intervals):
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def load_labels(root: Path = DATA_ROOT) -> pd.DataFrame:
    """Parse labeled_anomalies.csv and fix its known problems.

    * `anomaly_sequences` / `class` are strings -> parse them safely.
    * Channel P-2 appears twice with different intervals -> keep one row with
      the union of both annotations (otherwise its windows are duplicated).
    * Intervals are clipped to the test length and overlapping ones merged.
    """
    df = pd.read_csv(root / "labeled_anomalies.csv")
    df["anomaly_sequences"] = df["anomaly_sequences"].apply(ast.literal_eval)
    df["class"] = df["class"].str.strip("[]").str.split(",").apply(lambda xs: [x.strip() for x in xs])
    rows = []
    for chan, group in df.groupby("chan_id", sort=False):
        first = group.iloc[0]
        intervals = [iv for seqs in group["anomaly_sequences"] for iv in seqs]
        n = int(first["num_values"])
        clipped = [(max(0, a), min(n - 1, b)) for a, b in intervals if a <= b and a < n]
        rows.append({
            "chan_id": chan,
            "spacecraft": first["spacecraft"],
            "intervals": merge_intervals(clipped),
            "classes": [c for cs in group["class"] for c in cs],
            "num_values": n,
            "duplicate_rows": len(group),
        })
    return pd.DataFrame(rows)


@dataclass
class Channel:
    chan_id: str
    spacecraft: str
    train: np.ndarray            # (n_train, n_cols); column 0 = telemetry, rest = one-hot commands
    test: np.ndarray             # (n_test, n_cols)
    intervals: list[tuple[int, int]]
    notes: list[str] = field(default_factory=list)

    @property
    def point_labels(self) -> np.ndarray:
        y = np.zeros(len(self.test), dtype=np.int8)
        for a, b in self.intervals:
            y[a:b + 1] = 1
        return y


def load_channel(row: pd.Series, root: Path = DATA_ROOT) -> Channel:
    train = np.load(root / "train" / f"{row.chan_id}.npy", allow_pickle=False).astype(np.float64)
    test = np.load(root / "test" / f"{row.chan_id}.npy", allow_pickle=False).astype(np.float64)
    notes = []
    if len(test) != row.num_values:
        raise ValueError(f"{row.chan_id}: test length {len(test)} != num_values {row.num_values}")
    if train.shape[1] != test.shape[1]:
        raise ValueError(f"{row.chan_id}: train/test column mismatch")
    for name, arr in (("train", train), ("test", test)):
        bad = ~np.isfinite(arr)
        if bad.any():  # none in the released data, but never let NaN/inf reach features
            notes.append(f"{name}: forward-filled {int(bad.sum())} non-finite values")
            arr[bad] = np.nan
            arr[:] = pd.DataFrame(arr).ffill().fillna(0.0).to_numpy()
    if np.ptp(train[:, 0]) < 1e-9:
        notes.append("flat telemetry in training data")
    if row.duplicate_rows > 1:
        notes.append(f"{row.duplicate_rows} label rows merged")
    return Channel(row.chan_id, row.spacecraft, train, test, list(row.intervals), notes)


def load_all(root: Path = DATA_ROOT) -> list[Channel]:
    labels = load_labels(root)
    return [load_channel(row, root) for row in labels.itertuples(index=False)]


def window_starts(n: int, window: int = WINDOW, step: int = STEP) -> np.ndarray:
    # Identical to the notebook: range(0, n - window, step)
    return np.arange(0, n - window, step)


def window_labels(starts: np.ndarray, intervals, window: int = WINDOW) -> np.ndarray:
    """A window is anomalous if it overlaps any (inclusive) labeled interval.

    Same rule as the notebook: not (window_end < a or window_start > b), with
    window_end = start + window.
    """
    ends = starts + window
    y = np.zeros(len(starts), dtype=np.int8)
    for a, b in intervals:
        y |= ~((ends < a) | (starts > b))
    return y

"""Read original .npy arrays without pickle; never import upstream trained models."""
import ast
import csv
from pathlib import Path
import numpy as np
from .validation import validate_array, validate_intervals


def read_metadata(root: str | Path) -> dict:
    path = Path(root) / "labeled_anomalies.csv"
    result = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            channel = row["chan_id"]
            # Upstream P-2 is duplicated with conflicting labels. Reject it explicitly if selected.
            if channel in result:
                result[channel] = {"conflict": True}
            else:
                result[channel] = row
    return result


def load_channel(root: str | Path, channel: str) -> tuple[np.ndarray, np.ndarray, dict]:
    root = Path(root)
    row = read_metadata(root).get(channel)
    if row is None or row.get("conflict"):
        raise ValueError(f"{channel}: missing or conflicting metadata")
    if row["spacecraft"] not in {"SMAP", "MSL"}:
        raise ValueError(f"{channel}: unknown mission")
    arrays = []
    for split in ["train", "test"]:
        path = root / split / f"{channel}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"{channel}: missing {path}")
        array = np.load(path, allow_pickle=False, mmap_mode="r")
        validate_array(array, f"{channel}/{split}")
        arrays.append(array)
    train, test = arrays
    if train.shape[1] != test.shape[1]:
        raise ValueError(f"{channel}: train/test feature mismatch")
    if int(row["num_values"]) != len(test):
        raise ValueError(f"{channel}: test length does not match metadata")
    intervals = validate_intervals(ast.literal_eval(row["anomaly_sequences"]), len(test))
    return train, test, {"channel": channel, "mission": row["spacecraft"], "intervals": intervals,
                          "classes": row["class"], "train_shape": list(train.shape), "test_shape": list(test.shape)}

"""Export a small, self-contained bundle for the Streamlit dashboard.

The dashboard must run where the raw dataset is absent (e.g. Streamlit Cloud),
so everything it shows is written to results/app/:
  channels.json   per-channel metadata, intervals, cleaning notes
  series.npz      test telemetry (float16) per channel
  windows.csv.gz  window start, label, out-of-fold probability and alarm

Usage:  python -m src.spacecraft_ad.export   (after experiment.py)
"""
from __future__ import annotations

import json

import numpy as np

from .data import load_all
from .experiment import RESULTS, engineered_dataset

APP_DIR = RESULTS / "app"


def export() -> None:
    APP_DIR.mkdir(parents=True, exist_ok=True)
    df = engineered_dataset()
    prob, pred = np.load(RESULTS / "oof_hist_gb.npy")
    windows = df[["chan_id", "window_start", "label"]].copy()
    windows["prob"] = prob.round(4)
    windows["alarm"] = pred.astype(int)
    windows.to_csv(APP_DIR / "windows.csv.gz", index=False, compression="gzip")

    meta, series = [], {}
    for ch in load_all():
        x = ch.test[:, 0]
        series[ch.chan_id] = x.astype(np.float16)
        meta.append({
            "chan_id": ch.chan_id, "spacecraft": ch.spacecraft, "n_test": len(x), "n_train": len(ch.train),
            "n_commands": ch.test.shape[1] - 1, "intervals": [list(map(int, iv)) for iv in ch.intervals],
            "notes": ch.notes,
        })
    np.savez_compressed(APP_DIR / "series.npz", **series)
    (APP_DIR / "channels.json").write_text(json.dumps(meta, indent=1))
    size = sum(p.stat().st_size for p in APP_DIR.iterdir()) / 1e6
    print(f"exported {len(meta)} channels to {APP_DIR} ({size:.1f} MB)")


if __name__ == "__main__":
    export()

"""Download the NASA SMAP/MSL telemetry anomaly dataset.

The Kaggle dataset `patrickfleith/nasa-anomaly-detection-dataset-smap-msl` is a
re-upload of the original Telemanom archive (Hundman et al., 2018). Kaggle
needs an API token, so by default we pull the identical files from a public
Hugging Face mirror pinned to a fixed revision. If you already downloaded the
Kaggle zip, pass `--from-dir <unzipped folder>` instead.

Layout produced under data/raw/:
    labeled_anomalies.csv
    train/<chan>.npy   (82 files)
    test/<chan>.npy    (82 files)
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REPO = "appleparan/telemanom"
REVISION = "2d22e1061be83a88b7b9e48df35163d5147adc9d"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}"
ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"


def _fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urlopen(url, timeout=120) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    tmp.replace(dest)


def _channels(csv_path: Path) -> list[str]:
    with csv_path.open() as fh:
        return [row["chan_id"] for row in csv.DictReader(fh)]


def download(root: Path = ROOT) -> None:
    labels = root / "labeled_anomalies.csv"
    _fetch(f"{BASE}/labeled_anomalies.csv", labels)
    jobs = [(f"{BASE}/data/data/{split}/{ch}.npy", root / split / f"{ch}.npy")
            for ch in _channels(labels) for split in ("train", "test")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda job: _fetch(*job), jobs))
    print(f"Dataset ready in {root} ({len(jobs)} arrays)")


def copy_from(src: Path, root: Path = ROOT) -> None:
    """Use a manually downloaded Kaggle copy (handles its nested data/data/ folder)."""
    csv_path = next(src.rglob("labeled_anomalies.csv"))
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csv_path, root / "labeled_anomalies.csv")
    for split in ("train", "test"):
        folder = next(p for p in src.rglob(split) if p.is_dir() and any(p.glob("*.npy")))
        shutil.copytree(folder, root / split, dirs_exist_ok=True)
    print(f"Copied dataset from {src} to {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-dir", type=Path, help="unzipped Kaggle dataset folder")
    args = parser.parse_args()
    copy_from(args.from_dir) if args.from_dir else download()
    sys.exit(0)

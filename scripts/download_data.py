"""Download only requested original arrays; pin revisions and verify checksums on reuse."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import requests
from src.config import load_config, write_json

HF_REPO = "appleparan/telemanom"


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def fetch(url: str, path: Path, expected: str | None = None) -> dict:
    if path.exists():
        if expected is None or sha256(path) != expected:
            raise ValueError(f"Refusing unverified existing file: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            with requests.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with tmp.open("wb") as handle:
                    for block in response.iter_content(65536):
                        handle.write(block)
            if expected and sha256(tmp) != expected:
                raise ValueError(f"Checksum mismatch for {url}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return {"url": url, "sha256": sha256(path), "bytes": path.stat().st_size,
            "downloaded_utc": datetime.now(timezone.utc).isoformat()}


def download(cfg: dict) -> dict:
    root = Path(cfg["data"]["root"])
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if cfg["data"].get("source_revision") and manifest["revision"] != cfg["data"]["source_revision"]:
            raise ValueError("Cached dataset revision differs from configured source_revision")
    else:
        revision = cfg["data"].get("source_revision")
        if revision is None:
            response = requests.get(f"https://huggingface.co/api/datasets/{HF_REPO}", timeout=30)
            response.raise_for_status()
            revision = response.json()["sha"]
        manifest = {"repository": HF_REPO, "revision": revision, "files": {}}
    # Labels are bundled in the same pinned mirror as the original numpy arrays.
    paths = ["labeled_anomalies.csv"] + [f"{split}/{channel}.npy" for channel in cfg["channels"] for split in ["train", "test"]]
    for rel in paths:
        remote = rel if rel.endswith(".csv") else f"data/data/{rel}"
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{manifest['revision']}/{remote}"
        old = manifest["files"].get(rel)
        entry = fetch(url, root / rel, old["sha256"] if old else None)
        manifest["files"][rel] = old or entry
        write_json(manifest_path, manifest)
        print(f"Verified {rel}: {entry['bytes']:,} bytes", flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    download(load_config(parser.parse_args().config))

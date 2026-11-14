"""Configuration and reproducible artifact IO."""
import hashlib
import json
from pathlib import Path
import re
import yaml


def merge(base: dict, update: dict) -> dict:
    result = dict(base)
    for key, value in update.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def load_config(path: str | Path, validate: bool = True) -> dict:
    path = Path(path)
    # JSON scientific notation (e.g. 1e-05) is not a float under YAML 1.1.
    cfg = json.loads(path.read_text()) if path.suffix.lower() == ".json" else yaml.safe_load(path.read_text())
    if "extends" in cfg:
        cfg = merge(load_config(path.parent / cfg.pop("extends"), validate=False), cfg)
    if not validate:
        return cfg
    if not re.fullmatch(r"[A-Za-z0-9_-]+", cfg.get("run_id", "")):
        raise ValueError("run_id must contain only letters, numbers, underscores and hyphens")
    if not cfg.get("channels") or len(set(cfg["channels"])) != len(cfg["channels"]):
        raise ValueError("channels must be nonempty and unique")
    for channel in cfg["channels"]:
        if not re.fullmatch(r"[A-Z]+-\d+", channel):
            raise ValueError(f"Invalid channel ID: {channel}")
    t, m, d = cfg["training"], cfg["model"], cfg["data"]
    if min(t["batch_size"], t["epochs"], t["patience"], t["train_stride"], m["sequence_length"]) < 1:
        raise ValueError("Training counts and sequence length must be positive")
    if not 0 < d["fit_fraction"] < d["fit_fraction"] + d["validation_fraction"] < 1:
        raise ValueError("Invalid chronological split fractions")
    if not 0 < cfg["detection"]["threshold_quantile"] < 1:
        raise ValueError("Invalid threshold quantile")
    return cfg


def fingerprint(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

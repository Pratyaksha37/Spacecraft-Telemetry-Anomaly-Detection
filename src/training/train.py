"""Train and evaluate independent telemetry channels with reproducible checkpoints."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from src.config import load_config, fingerprint, write_json
from src.data.loader import load_channel
from src.data.preprocessing import TelemetryScaler, split_indices
from src.detection.error_scoring import absolute_error
from src.detection.policy import fit_policy, apply_policy
from src.detection.smoothing import ewma
from src.detection.thresholding import calibrate_threshold, detect
from src.evaluation.metrics import evaluate, aggregate, labels_from_intervals
from src.models.baseline import rolling_zscore
from src.models.lstm_model import SequenceDataset, TelemetryLSTM
from src.training.trainer import train_model, predict


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def experiment_key(cfg: dict, channel: str):
    root = Path(cfg["data"]["root"])
    hashes = {str(path.relative_to(root)): file_hash(path) for path in [root / "labeled_anomalies.csv", root / f"train/{channel}.npy", root / f"test/{channel}.npy"]}
    source_root = Path(__file__).resolve().parents[1]
    source = {str(p.relative_to(source_root)): file_hash(p) for folder in ["data", "models", "training", "detection", "evaluation"] for p in sorted((source_root / folder).glob("*.py"))}
    return fingerprint({"config": cfg, "files": hashes, "source": source}), hashes


def paths_for(cfg: dict, channel: str):
    directory = Path(cfg["output_root"]) / cfg["run_id"] / channel
    return directory, directory, directory / "predictions.npz"


def verify_result(cfg, channel, key):
    result_dir, work, artifact = paths_for(cfg, channel)
    summary_path = result_dir / "summary.json"
    if not summary_path.exists():
        return False
    summary = json.loads(summary_path.read_text())
    if summary["experiment_key"] != key:
        raise ValueError(f"{channel}: existing result belongs to another data/code/configuration; use a new run_id")
    for path, expected in [(artifact, summary["artifact_sha256"]), (work / "best.pt", summary["checkpoint_sha256"])]:
        if not path.exists() or file_hash(path) != expected:
            raise ValueError(f"{channel}: missing or corrupted artifact: {path}")
    return True


def run_channel(cfg: dict, channel: str):
    result_dir, work, artifact = paths_for(cfg, channel)
    key, hashes = experiment_key(cfg, channel)
    if verify_result(cfg, channel, key):
        print(f"{channel}: verified complete; skipping", flush=True)
        return
    started = time.perf_counter()
    result_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    write_json(result_dir / "status.json", {"status": "running", "channel": channel})
    try:
        train, test, metadata = load_channel(cfg["data"]["root"], channel)
        window = cfg["model"]["sequence_length"]
        if len(test) <= window or cfg["detection"]["baseline_window"] > window:
            raise ValueError("Test too short, or baseline window exceeds shared evaluation warmup")
        fit_end, validation_end = split_indices(len(train), cfg["data"]["fit_fraction"], cfg["data"]["validation_fraction"], window)
        scaler = TelemetryScaler(cfg["data"]["telemetry_column"]).fit(train[:fit_end])
        transformed = scaler.transform(train, cfg["data"]["include_commands"])
        transformed_test = scaler.transform(test, cfg["data"]["include_commands"])
        target_column = scaler.column if cfg["data"]["include_commands"] else 0
        write_json(work / "scaler.json", {**asdict(scaler), "include_commands": cfg["data"]["include_commands"]})
        write_json(result_dir / "config.json", cfg)
        write_json(result_dir / "data.json", {**metadata, "fit_end": fit_end, "validation_end": validation_end,
                                             "calibration_end": len(train), "telemetry_column": scaler.column,
                                             "command_features": train.shape[1] - 1, "sha256": hashes})
        model, device, history, training_info = train_model(transformed, fit_end, validation_end, cfg, work, key, target_column)
        # Inference explicitly reconstructs the model from the saved best checkpoint.
        del model
        saved = torch.load(work / "best.pt", map_location="cpu", weights_only=True)
        model = TelemetryLSTM(**saved["model_spec"]).to(device)
        model.load_state_dict(saved["state_dict"])
        calibration_set = SequenceDataset(transformed, window, start=validation_end, target_column=target_column)
        calibration_forecast = predict(model, calibration_set, cfg["training"]["batch_size"], device)
        calibration_errors = absolute_error(transformed[validation_end:, target_column], calibration_forecast)
        # EWMA reset policy is identical for calibration and test scoring.
        calibration_scores = ewma(calibration_errors, cfg["detection"]["ewma_span"])
        d = cfg["detection"]
        policy = fit_policy(calibration_scores, d["threshold_quantile"], d["sigma_multiplier"], d["enter_count"], d["release_fraction"], d["release_count"])
        threshold = policy["upper"]
        baseline_center_train, baseline_scores_train = rolling_zscore(transformed[:, target_column], cfg["detection"]["baseline_window"], cfg["detection"]["baseline_std_floor"])
        baseline_threshold = calibrate_threshold(baseline_scores_train[validation_end:], cfg["detection"]["threshold_quantile"])
        inference_started = time.perf_counter()
        forecast = predict(model, SequenceDataset(transformed_test, window, target_column=target_column), cfg["training"]["batch_size"], device)
        inference_seconds = time.perf_counter() - inference_started
        actual = transformed_test[window:, target_column]
        errors = absolute_error(actual, forecast)
        scores = ewma(errors, cfg["detection"]["ewma_span"])
        predicted = apply_policy(scores, policy)
        baseline_center, baseline_scores = rolling_zscore(transformed_test[:, target_column], cfg["detection"]["baseline_window"], cfg["detection"]["baseline_std_floor"])
        baseline_scores = baseline_scores[window:]
        baseline_predicted = detect(baseline_scores, baseline_threshold)
        # Test labels enter only AFTER both models' thresholds and predictions are fixed.
        truth = labels_from_intervals(len(test), metadata["intervals"])
        metrics = {"baseline": evaluate(truth[window:], baseline_predicted), "lstm": evaluate(truth[window:], predicted)}
        artifact.parent.mkdir(parents=True, exist_ok=True)
        def pad(values):
            return np.r_[np.full(window, np.nan), values]
        tmp = artifact.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, index=np.arange(len(test)), actual=np.asarray(test[:, scaler.column], dtype=np.float32),
                            lstm_forecast=pad(scaler.inverse_target(forecast)), baseline_forecast=pad(scaler.inverse_target(baseline_center[window:])),
                            raw_error=pad(errors), lstm_score=pad(scores), baseline_score=pad(baseline_scores),
                            lstm_predicted=np.r_[np.zeros(window, dtype=bool), predicted],
                            baseline_predicted=np.r_[np.zeros(window, dtype=bool), baseline_predicted],
                            truth=truth, scored=np.arange(len(test)) >= window)
        tmp.replace(artifact)
        summary = {"channel": channel, "mission": metadata["mission"], "experiment_key": key,
                   "completed_utc": datetime.now(timezone.utc).isoformat(), "metrics": metrics,
                   "thresholds": {"lstm": threshold, "baseline": baseline_threshold},
                   "threshold_method": "Training-calibrated margin and causal confirmation/release for LSTM; calibration quantile for baseline",
                   "scoring_start": window, "scored_points": len(test) - window,
                   "checkpoint_bytes": (work / "best.pt").stat().st_size,
                   "checkpoint_sha256": file_hash(work / "best.pt"), "artifact_sha256": file_hash(artifact),
                   "history": history, "training": training_info, "policies": {"lstm": policy},
                   "inference_seconds": inference_seconds, "total_seconds_this_invocation": time.perf_counter() - started,
                   "limitations": ["Upstream telemetry scaled using test-set min/max", "Three-channel exploratory benchmark", "First 250 test points are context, excluded from metrics"]}
        write_json(result_dir / "summary.json", summary)
        write_json(result_dir / "status.json", {"status": "complete", "channel": channel})
        print(json.dumps({"channel": channel, "metrics": metrics}), flush=True)
    except Exception as error:
        write_json(result_dir / "status.json", {"status": "failed", "channel": channel, "error": str(error), "traceback": traceback.format_exc()})
        raise


def build_aggregate(cfg):
    summaries = []
    failed, pending = [], []
    for channel in cfg["channels"]:
        directory, _, _ = paths_for(cfg, channel)
        summary_path = directory / "summary.json"
        if summary_path.exists():
            summaries.append(json.loads(summary_path.read_text()))
        elif (directory / "status.json").exists():
            failed.append(json.loads((directory / "status.json").read_text()))
        else:
            pending.append(channel)
    output = {"run_id": cfg["run_id"], "requested_channels": cfg["channels"], "completed_channels": [s["channel"] for s in summaries],
              "failed_channels": failed, "pending_channels": pending,
              "metrics": {kind: aggregate([s["metrics"][kind] for s in summaries]) for kind in ["baseline", "lstm"]},
              "training_seconds": sum(s["training"]["training_seconds"] for s in summaries),
              "inference_seconds": sum(s["inference_seconds"] for s in summaries),
              "checkpoint_bytes": sum(s["checkpoint_bytes"] for s in summaries),
              "software": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "torch", "streamlit", "plotly"]},
              "python": platform.python_version(), "platform": platform.platform()}
    write_json(Path(cfg["output_root"]) / cfg["run_id"] / "aggregate.json", output)
    import csv
    dest = Path(cfg["output_root"]) / cfg["run_id"] / "metrics.csv"
    with dest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["channel", "mission", "model", "level", "precision", "recall", "f1", "tp", "fp", "fn", "tn"])
        writer.writeheader()
        for summary in summaries:
            for model, metrics in summary["metrics"].items():
                for level, counts in metrics.items():
                    writer.writerow({"channel": summary["channel"], "mission": summary["mission"], "model": model, "level": level, **counts})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--channel", help="Run exactly one configured channel in this process")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.channel:
        if args.channel not in cfg["channels"]:
            raise ValueError("Channel not selected in configuration")
        run_channel(cfg, args.channel)
        return
    try:
        if not args.aggregate_only:
            for channel in cfg["channels"]:
                print(f"\n=== {channel}: training and evaluation ===", flush=True)
                subprocess.run([sys.executable, "-m", "src.training.train", "--config", args.config, "--channel", channel],
                               check=True, env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1", "OMP_NUM_THREADS": str(cfg["training"]["cpu_threads"]), "OPENBLAS_NUM_THREADS": "1"})
    finally:
        print(json.dumps(build_aggregate(cfg), indent=2), flush=True)


if __name__ == "__main__":
    main()

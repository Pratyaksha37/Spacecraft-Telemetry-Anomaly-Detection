"""Train one channel at a time, restoring the best validation checkpoint for inference."""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.config import write_json
from src.models.lstm_model import TelemetryLSTM, SequenceDataset


def seed_everything(seed: int, threads: int = 2):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested not in {"cpu", "mps", "cuda"}:
        raise ValueError(f"Unknown device: {requested}")
    if requested == "cuda" and not torch.cuda.is_available() or requested == "mps" and not torch.backends.mps.is_available():
        print(f"WARNING: {requested} unavailable; falling back to CPU", flush=True)
        requested = "cpu"
    return torch.device(requested)


def save_checkpoint(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def predict(model, dataset, batch_size, device) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for x, _ in DataLoader(dataset, batch_size=batch_size, num_workers=0, shuffle=False):
            outputs.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(outputs)


def train_model(data: np.ndarray, fit_end: int, validation_end: int, cfg: dict, work: Path,
                experiment_key: str, target_column: int = 0):
    t, m = cfg["training"], cfg["model"]
    seed_everything(cfg["seed"], t["cpu_threads"])
    device = select_device(t["device"])
    model_spec = {"input_size": data.shape[1], "hidden_size": m["hidden_size"], "num_layers": m["num_layers"], "dropout": m["dropout"]}
    model = TelemetryLSTM(**model_spec).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["learning_rate"])
    train_set = SequenceDataset(data, m["sequence_length"], stop=fit_end, target_column=target_column, stride=t["train_stride"])
    validation_set = SequenceDataset(data, m["sequence_length"], start=fit_end, stop=validation_end, target_column=target_column)
    loader = DataLoader(train_set, batch_size=t["batch_size"], shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_set, batch_size=t["batch_size"], num_workers=0)
    history, start, best_loss, stale, best_state = [], 0, float("inf"), 0, None
    checkpoint = work / "last.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["experiment_key"] != experiment_key:
            raise ValueError("Existing checkpoint does not match data, code and configuration; choose a new run ID")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        history, start, best_loss, stale = saved["history"], saved["epoch"] + 1, saved["best_loss"], saved["stale"]
        best_state = saved["best_state"]
        torch.set_rng_state(saved["rng_state"])
        if device.type == "cuda" and saved.get("cuda_rng_state"):
            torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
        print(f"Resuming after epoch {start}", flush=True)
    started = time.perf_counter()
    fallback = None
    for epoch in range(start, t["epochs"]):
        if stale >= t["patience"]:
            break
        epoch_started = time.perf_counter()
        model.train()
        total, count = 0.0, 0
        for batch, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            # MPS unsupported operations can be retried on CPU without discarding the experiment.
            try:
                loss = torch.nn.functional.mse_loss(model(x), y)
                loss.backward()
            except (NotImplementedError, RuntimeError) as error:
                if device.type != "mps" or not any(word in str(error).lower() for word in ["not implemented", "not supported", "unsupported"]):
                    raise
                fallback = str(error)
                device = torch.device("cpu")
                model.to(device)
                for state in optimizer.state.values():
                    for key, value in state.items():
                        if torch.is_tensor(value):
                            state[key] = value.cpu()
                optimizer.zero_grad(set_to_none=True)
                x, y = x.cpu(), y.cpu()
                loss = torch.nn.functional.mse_loss(model(x), y)
                loss.backward()
                torch.mps.empty_cache()
                print("MPS operation unsupported; continued on CPU", flush=True)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["gradient_clip"])
            optimizer.step()
            total += float(loss.detach().cpu()) * len(x)
            count += len(x)
        model.eval()
        validation_total = 0.0
        with torch.no_grad():
            for x, y in validation_loader:
                prediction = model(x.to(device))
                validation_total += float(torch.nn.functional.mse_loss(prediction, y.to(device), reduction="sum").cpu())
        validation_loss = validation_total / len(validation_set)
        if not np.isfinite(validation_loss):
            raise ValueError("Nonfinite validation loss")
        if validation_loss < best_loss - t["min_delta"]:
            best_loss, stale, best_state = validation_loss, 0, cpu_state(model)
        else:
            stale += 1
        history.append({"epoch": epoch + 1, "train_loss": total / count, "validation_loss": validation_loss,
                        "seconds": time.perf_counter() - epoch_started})
        save_checkpoint(checkpoint, {"state_dict": cpu_state(model), "optimizer": optimizer.state_dict(),
                                    "model_spec": model_spec, "experiment_key": experiment_key, "epoch": epoch,
                                    "best_loss": best_loss, "stale": stale, "best_state": best_state,
                                    "history": history, "rng_state": torch.get_rng_state(),
                                    "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
        write_json(work / "history.json", history)
        print(f"epoch {epoch + 1:02d} train={total/count:.5f} val={validation_loss:.5f} time={history[-1]['seconds']:.1f}s", flush=True)
    model.load_state_dict(best_state)
    save_checkpoint(work / "best.pt", {"state_dict": best_state, "model_spec": model_spec, "experiment_key": experiment_key,
                                      "sequence_length": m["sequence_length"], "target_column": target_column})
    return model, device, history, {"device": str(device), "fallback": fallback,
                                   "training_seconds_this_invocation": time.perf_counter() - started,
                                   "training_seconds": sum(row["seconds"] for row in history),
                                   "parameters": sum(p.numel() for p in model.parameters()),
                                   "best_epoch": min(history, key=lambda row: row["validation_loss"])["epoch"]}

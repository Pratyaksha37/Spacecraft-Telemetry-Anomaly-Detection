"""Run every experiment and write results/ (metrics JSON, markdown table, figures).

Usage:  python -m src.spacecraft_ad.experiment
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

from . import models
from .data import DATA_ROOT, WINDOW, load_all, load_labels, window_labels, window_starts
from .features import NOTEBOOK_FEATURES, channel_features, feature_columns, notebook_features
from .metrics import best_f1_threshold, event_metrics, window_metrics

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
CACHE = ROOT / "data" / "processed"
SEED = 42


# ---------------------------------------------------------------- datasets
def notebook_replica_dataset() -> pd.DataFrame:
    """The notebook's dataset, built exactly as it does (raw CSV rows, P-2 twice, channel 0, test files)."""
    import ast
    raw = pd.read_csv(DATA_ROOT / "labeled_anomalies.csv")
    frames = []
    for row in raw.itertuples(index=False):
        x = np.load(DATA_ROOT / "test" / f"{row.chan_id}.npy")[:, 0]
        starts = window_starts(len(x))
        f = notebook_features(x, starts)
        f["label"] = window_labels(starts, ast.literal_eval(row.anomaly_sequences))
        f["chan_id"] = row.chan_id
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def engineered_dataset() -> pd.DataFrame:
    cache = CACHE / "features.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    frames = []
    for ch in load_all():
        f = channel_features(ch)
        f["label"] = window_labels(f["window_start"].to_numpy(), ch.intervals)
        f["chan_id"], f["spacecraft"] = ch.chan_id, ch.spacecraft
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


def impute(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    med = train.median()  # fitted on the training side only (the notebook used the full dataset)
    return train.fillna(med).fillna(0.0), test.fillna(med).fillna(0.0)


# ---------------------------------------------------------------- protocols
def notebook_protocol(df: pd.DataFrame, cols: list[str], model_names: list[str]) -> dict:
    """Random stratified 80/20 split of windows, as in the notebook."""
    X, y = df[cols], df["label"].to_numpy()
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=y)
    Xtr, Xte = impute(X.iloc[idx_tr], X.iloc[idx_te])
    out = {}
    for name in model_names:
        model = models.build(name, y[idx_tr])
        model.fit(Xtr, y[idx_tr])
        prob = model.predict_proba(Xte)[:, 1]
        out[name] = window_metrics(y[idx_te], prob, 0.5)
    return out


def leak_rate(df: pd.DataFrame) -> float:
    """Share of test windows (random split) that have an overlapping neighbour in the training set."""
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=df["label"])
    in_train = np.zeros(len(df), bool)
    in_train[idx_tr] = True
    same_prev = df["chan_id"].eq(df["chan_id"].shift(1)).to_numpy()
    same_next = df["chan_id"].eq(df["chan_id"].shift(-1)).to_numpy()
    prev_tr = np.roll(in_train, 1) & same_prev
    next_tr = np.roll(in_train, -1) & same_next
    return float((prev_tr | next_tr)[idx_te].mean())


def grouped_oof(df: pd.DataFrame, cols: list[str], name: str, n_splits: int = 5,
                tune_threshold: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Leakage-free out-of-fold predictions: every channel is predicted by a model that never saw it.

    The decision threshold for each outer fold is chosen on *inner* out-of-fold predictions
    of that fold's training channels, so the test channels never influence it.
    """
    X, y, groups = df[cols], df["label"].to_numpy(), df["chan_id"].to_numpy()
    prob = np.zeros(len(df))
    pred = np.zeros(len(df), dtype=int)
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        Xtr, Xte = impute(X.iloc[tr], X.iloc[te])
        model = models.build(name, y[tr])
        threshold = 0.5
        if tune_threshold:
            inner = np.zeros(len(tr))
            for itr, ite in GroupKFold(4).split(Xtr, y[tr], groups[tr]):
                m = clone(model).fit(Xtr.iloc[itr], y[tr][itr])
                inner[ite] = m.predict_proba(Xtr.iloc[ite])[:, 1]
            threshold = best_f1_threshold(y[tr], inner)
        model.fit(Xtr, y[tr])
        prob[te] = model.predict_proba(Xte)[:, 1]
        pred[te] = (prob[te] >= threshold).astype(int)
    return prob, pred


def summarise(df: pd.DataFrame, prob: np.ndarray, pred: np.ndarray) -> dict:
    res = window_metrics(df["label"].to_numpy(), prob, pred=pred)
    res.update(event_metrics(df, pred))
    return res


# ---------------------------------------------------------------- main
def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    report: dict = {}

    # 1) data cleaning audit
    labels = load_labels()
    channels = load_all()
    report["data"] = {
        "csv_rows": int(len(pd.read_csv(DATA_ROOT / "labeled_anomalies.csv"))),
        "unique_channels": len(labels),
        "smap_channels": int((labels.spacecraft == "SMAP").sum()),
        "msl_channels": int((labels.spacecraft == "MSL").sum()),
        "labeled_intervals": int(labels.intervals.map(len).sum()),
        "notes": {ch.chan_id: ch.notes for ch in channels if ch.notes},
    }

    # 2) the notebook, reproduced exactly
    replica = notebook_replica_dataset()
    report["replica"] = {
        "samples": len(replica), "anomaly_ratio": float(replica.label.mean()),
        "leak_rate": leak_rate(replica),
        "notebook_protocol": notebook_protocol(replica, NOTEBOOK_FEATURES, ["logreg", "random_forest", "hist_gb"]),
    }
    print("replica done", round(time.time() - t0), "s")

    # 3) engineered features on cleaned data
    df = engineered_dataset()
    cols = feature_columns(df)
    report["engineered"] = {"samples": len(df), "n_features": len(cols), "features": cols,
                            "anomaly_ratio": float(df.label.mean())}
    report["engineered"]["notebook_protocol"] = {
        "notebook_features": notebook_protocol(df, NOTEBOOK_FEATURES, ["random_forest"]),
        "all_features": notebook_protocol(df, cols, ["random_forest", "extra_trees", "hist_gb"]),
    }
    print("random-split done", round(time.time() - t0), "s")

    # 4) leakage-free: leave-channels-out
    grouped = {}
    prob, pred = grouped_oof(df, NOTEBOOK_FEATURES, "random_forest", tune_threshold=False)
    grouped["notebook RF, 9 features, thr 0.5"] = summarise(df, prob, pred)
    for name in ["logreg", "random_forest", "extra_trees", "hist_gb"]:
        prob, pred = grouped_oof(df, cols, name)
        grouped[f"{name}, all features, tuned thr"] = summarise(df, prob, pred)
        print(name, "done", round(time.time() - t0), "s")
        if name == "hist_gb":
            best_prob, best_pred = prob, pred
    # label-free baseline: nearest-nominal-window distance above the channel's own 99.5% nominal level
    unsup_score = df["nn_dist"].to_numpy() / df["nn_thresh"].to_numpy()
    grouped["unsupervised NN-distance (no labels)"] = summarise(df, unsup_score / (1 + unsup_score),
                                                                (unsup_score > 1).astype(int))
    report["grouped_cv"] = grouped

    # per-spacecraft breakdown for the best model
    report["best_by_spacecraft"] = {
        sc: summarise(df[df.spacecraft == sc].reset_index(drop=True),
                      best_prob[df.spacecraft.eq(sc).to_numpy()], best_pred[df.spacecraft.eq(sc).to_numpy()])
        for sc in ("SMAP", "MSL")
    }

    # feature importance of the final model (fitted on all channels) + save it
    final = models.build("hist_gb", df["label"].to_numpy())
    X, _ = impute(df[cols], df[cols].iloc[:1])
    final.fit(X, df["label"])
    report["importance"] = models.permutation_importance_grouped(final, X, df["label"].to_numpy(), cols,
                                                                groups=df["chan_id"].to_numpy())
    np.save(RESULTS / "oof_hist_gb.npy", np.vstack([best_prob, best_pred]))
    report["runtime_seconds"] = round(time.time() - t0, 1)

    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    from .report import write_report
    write_report(report, df, best_prob, best_pred)
    from .export import export
    export()  # small bundle for the Streamlit dashboard
    print("finished in", report["runtime_seconds"], "s")


if __name__ == "__main__":
    main()

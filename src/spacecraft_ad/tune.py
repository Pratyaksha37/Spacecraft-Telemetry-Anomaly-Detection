"""Random search for HistGradientBoosting hyper-parameters.

Scored by PR-AUC (average precision) of leave-channels-out predictions, so a
setting only wins if it generalises to sensors it has never seen. PR-AUC is
threshold-free and suited to a 14% positive class.

Usage:  python -m src.spacecraft_ad.tune [n_trials]
"""
from __future__ import annotations

import json
import sys

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, ParameterSampler

from . import models
from .experiment import RESULTS, engineered_dataset, impute
from .features import feature_columns

SPACE = {
    "learning_rate": [0.02, 0.05, 0.1],
    "max_iter": [200, 400, 800],
    "max_leaf_nodes": [7, 15, 31, 63],
    "min_samples_leaf": [20, 40, 80, 160],
    "l2_regularization": [0.0, 0.1, 1.0, 10.0],
    "max_features": [0.3, 0.5, 0.8, 1.0],
}


def grouped_pr_auc(df, cols, params) -> float:
    X, y, g = df[cols], df["label"].to_numpy(), df["chan_id"].to_numpy()
    prob = np.zeros(len(df))
    for tr, te in GroupKFold(5).split(X, y, g):
        Xtr, Xte = impute(X.iloc[tr], X.iloc[te])
        prob[te] = models.build("hist_gb", **params).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    return float(average_precision_score(y, prob))


def main(n_trials: int = 24) -> None:
    df = engineered_dataset()
    cols = feature_columns(df)
    trials = [dict(models.HIST_GB_PARAMS)] + list(ParameterSampler(SPACE, n_trials, random_state=0))
    results = []
    for i, params in enumerate(trials):
        score = grouped_pr_auc(df, cols, params)
        results.append({"pr_auc": score, **params})
        print(f"{i:2d}  pr_auc={score:.4f}  {params}", flush=True)
    results.sort(key=lambda r: -r["pr_auc"])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "tuning.json").write_text(json.dumps(results, indent=2))
    print("best:", results[0])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 24)

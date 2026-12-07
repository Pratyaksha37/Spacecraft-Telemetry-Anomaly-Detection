"""Model zoo. `random_forest` keeps the notebook's exact settings for a like-for-like comparison."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42

# Chosen by grouped (leave-channels-out) random search; see src/spacecraft_ad/tune.py.
# Two configs tied at PR-AUC ~0.617 (default 0.609); the more regularised one is kept.
HIST_GB_PARAMS = dict(learning_rate=0.1, max_iter=800, max_leaf_nodes=15, min_samples_leaf=80,
                      l2_regularization=10.0, max_features=0.5)


def build(name: str, y_train: np.ndarray | None = None, **overrides):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000,
                                                                  random_state=SEED))
    if name == "random_forest":  # notebook settings
        return RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=-1)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=400, min_samples_leaf=3, max_features=0.5,
                                    class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)
    if name == "hist_gb":
        params = {**HIST_GB_PARAMS, **overrides}
        return HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                              random_state=SEED, **params)
    raise ValueError(f"unknown model {name}")


def permutation_importance_grouped(model, X, y, cols, groups=None) -> dict[str, float]:
    """Permutation importance (drop in average precision) measured on held-out channels."""
    from sklearn.base import clone
    groups = groups if groups is not None else X.index.to_numpy()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(X, y, groups))
    m = clone(model).fit(X.iloc[tr], y[tr])
    r = permutation_importance(m, X.iloc[te], y[te], scoring="average_precision", n_repeats=5,
                               random_state=SEED, n_jobs=-1)
    order = np.argsort(-r.importances_mean)
    return {cols[i]: float(r.importances_mean[i]) for i in order}

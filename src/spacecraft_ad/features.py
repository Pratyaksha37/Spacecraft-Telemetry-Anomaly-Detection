"""Window features.

`notebook_features` replicates the 9 statistics from the reference notebook.

`channel_features` adds features that are *relative to each channel's own
nominal behaviour*, learned from that channel's training file (which the
notebook never uses). Raw statistics such as `mean` or `energy` mean different
things on different sensors; "how far is this window from what this sensor
normally does" transfers across sensors, which is what a detector has to do.

Everything here is label-free: labels are only used later by the classifier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

from .data import STEP, WINDOW, Channel, window_starts

NOTEBOOK_FEATURES = ["mean", "std", "min", "max", "range", "skew", "kurtosis", "energy", "zero_crossings"]

AR_LAGS = 10          # autoregressive order of the per-channel forecaster
REF_STEP = 5          # stride for nominal (training) reference windows
EPS = 1e-3            # telemetry is scaled to ~[-1, 1]; floor for flat channels


def notebook_features(x: np.ndarray, starts: np.ndarray, window: int = WINDOW) -> pd.DataFrame:
    """Exact replica of `extract_features` in the reference notebook (channel 0 only)."""
    rows = []
    for i in starts:
        w = x[i:i + window]
        rows.append({
            "mean": np.mean(w), "std": np.std(w), "min": np.min(w), "max": np.max(w),
            "range": np.max(w) - np.min(w), "skew": stats.skew(w), "kurtosis": stats.kurtosis(w),
            "energy": np.sum(w ** 2),
            "zero_crossings": np.sum(np.diff(np.sign(w - np.mean(w))) != 0),
        })
    out = pd.DataFrame(rows)
    return out.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------- helpers
def _ar_design(x: np.ndarray, cmds: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    lagged = sliding_window_view(x, lags)[:-1]                  # x[t-lags : t]
    cmd_now = cmds[lags:]                                        # commands at time t
    design = np.hstack([lagged, cmd_now, np.ones((len(lagged), 1))])
    return design, x[lags:]


def fit_forecaster(train: np.ndarray, lags: int = AR_LAGS, ridge: float = 1e-2) -> np.ndarray:
    """Ridge autoregression x[t] ~ x[t-1..t-lags] + commands[t] fitted on nominal training data."""
    design, target = _ar_design(train[:, 0], train[:, 1:], lags)
    gram = design.T @ design + ridge * np.eye(design.shape[1])
    return np.linalg.solve(gram, design.T @ target)


def forecast_residuals(series: np.ndarray, coef: np.ndarray, lags: int = AR_LAGS) -> np.ndarray:
    design, target = _ar_design(series[:, 0], series[:, 1:], lags)
    resid = np.abs(target - design @ coef)
    return np.concatenate([np.full(lags, np.nan), resid])        # aligned with time index


def _windows(x: np.ndarray, starts: np.ndarray, window: int) -> np.ndarray:
    return sliding_window_view(x, window, axis=0)[starts]


def _nn_distance(query: np.ndarray, ref: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    """Euclidean distance from each query window to its nearest reference window (RMS per point)."""
    d2 = (query ** 2).sum(1)[:, None] + (ref ** 2).sum(1)[None, :] - 2 * query @ ref.T
    d2 = np.maximum(d2, 0)
    if exclude_self:  # leave-one-out on overlapping training windows (exclusion zone)
        idx = np.arange(len(query))
        zone = WINDOW // REF_STEP
        mask = np.abs(idx[:, None] - idx[None, :]) < zone
        d2 = np.where(mask, np.inf, d2)
    return np.sqrt(d2.min(1) / query.shape[1])


class NominalProfile:
    """Everything learned about one channel from its (nominal) training file."""

    def __init__(self, train: np.ndarray):
        x = train[:, 0]
        self.mu = float(np.mean(x))
        self.sd = max(float(np.std(x)), EPS)
        self.lo, self.hi = float(np.min(x)), float(np.max(x))
        self.span = max(self.hi - self.lo, EPS)
        self.values = np.unique(np.round(x, 4))
        self.discrete = len(self.values) <= 10
        diffs = np.abs(np.diff(x))
        self.diff_q = max(float(np.quantile(diffs, 0.999)), EPS)
        self.change_rate = float(np.mean(diffs > 1e-6))
        self.cmd_rate = float(np.abs(np.diff(train[:, 1:], axis=0)).sum(1).mean())

        self.coef = fit_forecaster(train)
        r = forecast_residuals(train, self.coef)[AR_LAGS:]
        self.res_sd = max(float(np.std(r)), EPS)
        self.res_q = max(float(np.quantile(r, 0.999)), EPS)

        ref_starts = np.arange(0, len(x) - WINDOW + 1, REF_STEP)
        self.ref = _windows(x, ref_starts, WINDOW)
        self.ref_std_med = max(float(np.median(self.ref.std(1))), EPS)
        self.ref_mean_sd = max(float(np.std(self.ref.mean(1))), EPS)
        nn_self = _nn_distance(self.ref, self.ref, exclude_self=True)
        nn_self = nn_self[np.isfinite(nn_self)]
        self.nn_scale = max(float(np.quantile(nn_self, 0.95)) if len(nn_self) else EPS, EPS)
        # unsupervised threshold for the label-free baseline (99.5th pct of nominal NN distances)
        self.nn_thresh = max(float(np.quantile(nn_self, 0.995)) if len(nn_self) else EPS, EPS) / self.nn_scale


def channel_features(ch: Channel, data: np.ndarray | None = None) -> pd.DataFrame:
    """Notebook features + nominal-relative features for every test window of a channel."""
    data = ch.test if data is None else data
    x = data[:, 0]
    starts = window_starts(len(x))
    prof = NominalProfile(ch.train)
    feats = notebook_features(x, starts)

    win = _windows(x, starts, WINDOW)
    w_mean, w_std = win.mean(1), win.std(1)
    feats["z_mean"] = (w_mean - prof.mu) / prof.sd
    feats["abs_z_mean"] = np.abs(feats["z_mean"])
    feats["z_window_mean"] = (w_mean - prof.ref.mean(1).mean()) / prof.ref_mean_sd
    feats["log_std_ratio"] = np.log((w_std + EPS) / prof.ref_std_med)
    feats["z_max"] = (win.max(1) - prof.mu) / prof.sd
    feats["z_min"] = (win.min(1) - prof.mu) / prof.sd

    # out-of-envelope behaviour
    above = np.clip(win - prof.hi, 0, None)
    below = np.clip(prof.lo - win, 0, None)
    feats["frac_out_of_range"] = ((above > 1e-6) | (below > 1e-6)).mean(1)
    feats["max_exceed"] = np.maximum(above.max(1), below.max(1)) / prof.span
    novel = ~np.isin(np.round(win, 4), prof.values)
    feats["frac_novel_values"] = novel.mean(1) if prof.discrete else 0.0
    feats["is_discrete"] = float(prof.discrete)

    # dynamics
    d = np.abs(np.diff(win, axis=1))
    feats["max_jump"] = d.max(1) / prof.diff_q
    feats["change_rate_ratio"] = ((d > 1e-6).mean(1) + 1e-3) / (prof.change_rate + 1e-3)
    feats["slope"] = np.polyfit(np.arange(WINDOW), win.T, 1)[0] * WINDOW / prof.sd

    # forecasting residuals (Telemanom-style, but a cheap linear AR model)
    res = forecast_residuals(data, prof.coef)
    rwin = _windows(res, starts, WINDOW)
    feats["res_mean"] = np.nanmean(rwin, 1) / prof.res_sd
    feats["res_max"] = np.nanmax(rwin, 1) / prof.res_q
    feats["res_frac_3sd"] = np.nanmean(rwin > 3 * prof.res_sd, 1)

    # shape novelty: distance to the closest nominal window of the same channel
    feats["nn_dist"] = _nn_distance(win, prof.ref) / prof.nn_scale

    # command activity versus nominal
    cmd_changes = np.abs(np.diff(data[:, 1:], axis=0)).sum(1)
    cwin = _windows(np.concatenate([[0.0], cmd_changes]), starts, WINDOW)
    feats["cmd_activity_ratio"] = (cwin.mean(1) + 1e-3) / (prof.cmd_rate + 1e-3)

    # causal context: change w.r.t. the previous windows and lagged novelty scores
    prev_mean = pd.Series(w_mean).shift(1).rolling(4, min_periods=1).mean().bfill().to_numpy()
    feats["delta_prev_mean"] = (w_mean - prev_mean) / prof.sd
    for col in ("nn_dist", "res_mean", "abs_z_mean"):
        feats[f"{col}_lag1"] = feats[col].shift(1).bfill()
        feats[f"{col}_run_max"] = feats[col].rolling(4, min_periods=1).max()

    # causal stream normalisation: how unusual is this window compared with everything this
    # channel has produced *so far* in the test stream (expanding median / MAD of past windows only)
    for col in ("nn_dist", "res_mean", "abs_z_mean", "log_std_ratio"):
        s = feats[col]
        past = s.shift(1)
        med = past.expanding(min_periods=8).median()
        mad = (past - med).abs().expanding(min_periods=8).median()
        feats[f"{col}_stream_z"] = ((s - med) / (mad + 1e-3)).clip(-50, 50).fillna(0.0)

    feats["is_smap"] = float(ch.spacecraft == "SMAP")
    feats["nn_thresh"] = prof.nn_thresh
    feats.insert(0, "window_start", starts)
    return feats.replace([np.inf, -np.inf], np.nan)


def feature_columns(df: pd.DataFrame) -> list[str]:
    skip = {"window_start", "chan_id", "spacecraft", "label", "nn_thresh"}
    return [c for c in df.columns if c not in skip]

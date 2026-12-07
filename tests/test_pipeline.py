import numpy as np
import pandas as pd

from src.spacecraft_ad.data import Channel, merge_intervals, window_labels, window_starts
from src.spacecraft_ad.features import NOTEBOOK_FEATURES, channel_features, notebook_features
from src.spacecraft_ad.metrics import _runs, best_f1_threshold


def test_merge_intervals_union_and_sort():
    assert merge_intervals([[5350, 6575], [5300, 6420]]) == [(5300, 6575)]   # the P-2 duplicate
    assert merge_intervals([[10, 20], [0, 5], [21, 30]]) == [(0, 5), (10, 30)]


def test_windows_match_notebook_rule():
    starts = window_starts(200)
    assert list(starts) == list(range(0, 150, 25))
    y = window_labels(starts, [(120, 130)])
    # notebook: anomaly unless window_end < a or window_start > b, window_end = start + 50
    expected = [int(not (s + 50 < 120 or s > 130)) for s in starts]
    assert list(y) == expected


def _toy_channel(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(1500)
    train = np.c_[np.sin(t / 20) * 0.5 + rng.normal(0, 0.02, len(t)), np.zeros((len(t), 2))]
    test = np.c_[np.sin(t / 20) * 0.5 + rng.normal(0, 0.02, len(t)), np.zeros((len(t), 2))]
    test[800:900, 0] = 0.9          # injected stuck-high anomaly
    return Channel("X-1", "SMAP", train, test, [(800, 899)])


def test_features_are_finite_and_flag_injected_anomaly():
    ch = _toy_channel()
    f = channel_features(ch)
    assert set(NOTEBOOK_FEATURES) <= set(f.columns)
    num = f.drop(columns=["skew", "kurtosis"]).to_numpy(float)
    assert np.isfinite(num).all()
    y = window_labels(f["window_start"].to_numpy(), ch.intervals).astype(bool)
    assert f.loc[y, "nn_dist"].mean() > 3 * f.loc[~y, "nn_dist"].mean()
    assert f.loc[y, "res_mean"].max() > f.loc[~y, "res_mean"].max()


def test_features_are_causal():
    """Changing the future must not change features of earlier windows."""
    ch = _toy_channel()
    a = channel_features(ch)
    altered = ch.test.copy()
    altered[1200:, 0] += 5
    b = channel_features(ch, altered)
    early = a["window_start"] + 50 < 1200
    pd.testing.assert_frame_equal(a[early].reset_index(drop=True), b[early].reset_index(drop=True))


def test_notebook_features_flat_window():
    f = notebook_features(np.ones(120), window_starts(120))
    assert (f["std"] == 0).all() and f["skew"].isna().all()


def test_runs_and_threshold():
    assert _runs(np.array([0, 1, 1, 0, 1])) == [(1, 2), (4, 4)]
    y = np.array([0, 0, 1, 1])
    assert 0.3 < best_f1_threshold(y, np.array([0.1, 0.2, 0.8, 0.9])) <= 0.8

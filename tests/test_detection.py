import numpy as np
import pytest
from src.models.baseline import rolling_zscore
from src.detection.error_scoring import absolute_error
from src.detection.smoothing import ewma
from src.detection.thresholding import calibrate_threshold, detect
from src.evaluation.metrics import evaluate, aggregate, labels_from_intervals
from src.evaluation.event_evaluation import event_counts, mask_to_intervals


def test_baseline_causal():
    values = np.array([1., 1., 1., 100., 1.])
    center, score = rolling_zscore(values, 3, .1)
    assert center[3] == 1 and score[3] == 990
    changed = values.copy()
    changed[4] = -1000
    assert rolling_zscore(changed, 3, .1)[1][3] == score[3]


def test_errors_and_ewma():
    np.testing.assert_array_equal(absolute_error(np.array([1., 3]), np.array([2., 1])), [1, 2])
    np.testing.assert_allclose(ewma(np.array([0, 2, 0]), 3), [0, 1, .5])
    with pytest.raises(ValueError):
        absolute_error(np.zeros(2), np.zeros(3))


def test_threshold():
    threshold = calibrate_threshold(np.arange(100), .99)
    assert threshold == pytest.approx(98.01)
    assert detect(np.array([threshold, threshold + 1]), threshold).tolist() == [False, True]


def test_metrics():
    result = evaluate(np.array([0, 1, 1, 0, 0]), np.array([0, 0, 1, 1, 0]))
    assert result["point"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 2, "precision": .5, "recall": .5, "f1": .5}
    assert result["event"]["f1"] == 1
    assert aggregate([result, result])["point"]["tp"] == 2
    assert labels_from_intervals(5, [[2, 3]]).tolist() == [False, False, True, True, False]


def test_one_to_one_events():
    assert event_counts([[1, 3], [5, 8]], [[2, 7]]) == {"tp": 1, "fp": 0, "fn": 1}
    assert event_counts([[1, 9]], [[1, 2], [5, 6]]) == {"tp": 1, "fp": 1, "fn": 0}
    assert event_counts([[1, 4], [6, 8]], [[1, 8], [2, 3]])["tp"] == 2
    assert mask_to_intervals([1, 1, 0, 1], 250) == [[250, 251], [253, 253]]
    assert evaluate(np.zeros(4), np.zeros(4))["event"]["f1"] == 0

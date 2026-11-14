import numpy as np
import pytest
from src.config import load_config
from src.data.validation import validate_array, validate_intervals
from src.data.preprocessing import TelemetryScaler, split_indices
from src.data.loader import load_channel
from src.models.lstm_model import SequenceDataset


def test_default_config():
    cfg = load_config("configs/default.yaml")
    assert len(cfg["channels"]) == 3 and cfg["model"]["sequence_length"] == 250


@pytest.mark.parametrize("array", [np.array([]), np.ones(3), np.zeros((0, 2)), np.array([[np.nan]]), np.array([[np.inf]]), np.array([["x"]])])
def test_invalid_arrays(array):
    with pytest.raises(ValueError):
        validate_array(array, "test")


@pytest.mark.parametrize("intervals", [[[1, 10]], [[4, 3]], [[-1, 2]], [[1.5, 2]], [[1, 3], [3, 4]]])
def test_invalid_intervals(intervals):
    with pytest.raises(ValueError):
        validate_intervals(intervals, 10)


def test_scaling_no_test_fit():
    train = np.array([[1, 0], [3, 1]], dtype=np.float32)
    test = np.array([[100, 1]], dtype=np.float32)
    scaler = TelemetryScaler().fit(train)
    assert scaler.mean == 2 and scaler.scale == 1
    assert scaler.transform(test)[0, 0] == 98
    np.testing.assert_array_equal(scaler.transform(train)[:, 1], train[:, 1])
    np.testing.assert_allclose(scaler.inverse_target(scaler.transform(train)[:, 0]), train[:, 0])


def test_next_value_window():
    data = np.arange(600, dtype=np.float32).reshape(300, 2)
    dataset = SequenceDataset(data, 250)
    x, y = dataset[0]
    assert x.shape == (250, 2) and y.item() == data[250, 0]
    assert x[-1, 0].item() == data[249, 0]
    assert len(dataset) == 50
    later = SequenceDataset(data, 20, start=100, stop=110)
    assert later[0][0][0, 0] == data[80, 0]


def test_chronological_split():
    assert split_indices(1000, .7, .15, 250) == (700, 850)
    with pytest.raises(ValueError):
        split_indices(100, .7, .15, 250)


def test_loader(tmp_path):
    (tmp_path / "labeled_anomalies.csv").write_text('chan_id,spacecraft,anomaly_sequences,class,num_values\nP-1,SMAP,"[[2, 3]]",point,5\n')
    for split in ["train", "test"]:
        (tmp_path / split).mkdir()
        np.save(tmp_path / split / "P-1.npy", np.ones((5, 2)))
    train, test, meta = load_channel(tmp_path, "P-1")
    assert train.shape == test.shape == (5, 2)
    assert meta["intervals"] == [[2, 3]]
    with pytest.raises(ValueError):
        load_channel(tmp_path, "X-1")
    np.save(tmp_path / "test/P-1.npy", np.ones((5, 3)))
    with pytest.raises(ValueError, match="feature mismatch"):
        load_channel(tmp_path, "P-1")

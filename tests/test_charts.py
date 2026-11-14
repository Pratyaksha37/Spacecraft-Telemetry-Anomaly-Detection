import numpy as np
from app.charts import telemetry_chart


def test_chart_focus_and_overlay_controls_preserve_data():
    arrays = {"index": np.arange(30), "actual": np.arange(30), "lstm_forecast": np.arange(30) + 1,
              "scored": np.arange(30) >= 10}
    fig = telemetry_chart(arrays, "lstm", [[15, 18]], [[16, 19]], (12, 22), show_labels=False, show_forecast=False)
    assert fig.layout.xaxis.range == (12, 22)
    assert len(fig.data) == 2  # Actual signal and predicted event lane; no hidden forecast/label trace.
    np.testing.assert_array_equal(fig.data[0].x, np.arange(12, 23))
    assert fig.layout.transition.duration == 0

import json
from pathlib import Path
import numpy as np
from app.artifacts import load_artifacts
from src.detection.policy import apply_policy
from src.evaluation.metrics import evaluate, aggregate


def test_recorded_demo_metrics_and_policies_are_reproducible():
    records = []
    for channel in ['P-1','S-1','C-1']:
        record, metadata, arrays = load_artifacts('demo','sample',channel)
        mask = arrays['scored']
        assert metadata['channel']==channel
        np.testing.assert_array_equal(apply_policy(arrays['lstm_score'][mask],record['policies']['lstm']),arrays['lstm_predicted'][mask])
        for name in ['lstm','baseline']:
            assert evaluate(arrays['truth'][mask],arrays[name+'_predicted'][mask])==record['metrics'][name]
        records.append(record)
    overall = json.loads(Path('demo/sample/aggregate.json').read_text())
    for name in ['lstm','baseline']:
        assert aggregate([r['metrics'][name] for r in records])==overall['metrics'][name]

"""Load saved evaluation results and verify their alignment and checksum."""
import hashlib
import json
from pathlib import Path
import numpy as np


def load_artifacts(output_root, run_id, channel):
    directory = Path(output_root) / run_id / channel
    summary = json.loads((directory / 'summary.json').read_text())
    metadata = json.loads((directory / 'data.json').read_text())
    artifact = directory / 'predictions.npz'
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != summary['artifact_sha256']:
        raise ValueError(f'{channel}: prediction checksum mismatch')
    with np.load(artifact, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    required = {'index', 'actual', 'truth', 'scored', 'lstm_forecast', 'baseline_forecast',
                'raw_error', 'lstm_score', 'baseline_score', 'lstm_predicted', 'baseline_predicted'}
    if not required <= arrays.keys():
        raise ValueError('Incomplete prediction artifact')
    size = len(arrays['index'])
    if any(value.shape != (size,) for value in arrays.values()):
        raise ValueError('Prediction arrays have inconsistent shapes')
    if not np.array_equal(arrays['index'], np.arange(size)):
        raise ValueError('Prediction indices are misaligned')
    if not np.array_equal(arrays['scored'], arrays['index'] >= summary['scoring_start']):
        raise ValueError('Scored coverage is misaligned')
    if int(arrays['scored'].sum()) != summary['scored_points']:
        raise ValueError('Scored coverage disagrees with the summary')
    for name in ['actual', 'lstm_forecast', 'baseline_forecast', 'raw_error', 'lstm_score', 'baseline_score']:
        if not np.isfinite(arrays[name][arrays['scored']]).all():
            raise ValueError(f'Nonfinite scored values: {name}')
    return summary, metadata, arrays

"""Export saved channel and aggregate metrics as a Markdown report."""
import argparse
import json
from pathlib import Path
from app.artifacts import load_artifacts


def export_report(output_root, run_id, destination):
    overall = json.loads((Path(output_root)/run_id/'aggregate.json').read_text())
    rows = ['# Telemetry detection results', '',
            '| Channel | Detector | Precision | Recall | Point F1 | Event precision | Event recall | Event F1 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for channel in overall['completed_channels']:
        record, _, _ = load_artifacts(output_root, run_id, channel)
        for model, metrics in record['metrics'].items():
            values = [metrics[level][key] for level in ['point', 'event'] for key in ['precision', 'recall', 'f1']]
            rows.append(f'| {channel} | {model.upper()} | ' + ' | '.join(f'{v:.3f}' for v in values) + ' |')
    rows += ['', 'Point metrics use original labels without point adjustment. Events use one-to-one overlapping intervals.',
             'The initial forecasting context is excluded from evaluation. Thresholds are calibrated on training data.', '']
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text('\n'.join(rows))
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', default='demo')
    parser.add_argument('--run-id', default='sample')
    parser.add_argument('--destination', default='docs/results.md')
    args = parser.parse_args()
    print(export_report(args.output_root, args.run_id, args.destination))

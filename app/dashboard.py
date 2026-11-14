"""Browse saved telemetry predictions without starting model training."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from app.artifacts import load_artifacts
from app.charts import COLORS, PLOT_CONFIG, style_chart, telemetry_chart
from app.theme import CSS
from src.evaluation.event_evaluation import mask_to_intervals

st.set_page_config(page_title='Orbit — Telemetry lab', page_icon='◉', layout='wide')
st.markdown(CSS, unsafe_allow_html=True)

# An explicit output root is useful when inspecting another saved run.
configured = os.environ.get('SPACECRAFT_OUTPUT_ROOT')
roots = [Path(configured)] if configured else [ROOT / 'outputs', ROOT / 'demo']
runs = {}
for root in roots:
    if root.exists():
        for path in sorted(root.glob('*/aggregate.json'), reverse=True):
            label = 'Sample results' if root == ROOT / 'demo' else path.parent.name
            runs[label] = (root, path.parent.name)

with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-orbit"></span>Orbit</div>', unsafe_allow_html=True)
    st.caption('Spacecraft telemetry lab')
    st.divider()
    if not runs:
        st.info('No saved results. Run the training command to create an evaluation.')
        st.stop()
    selected = st.selectbox('Results', list(runs))
    output, run_id = runs[selected]
    try:
        overall = json.loads((output / run_id / 'aggregate.json').read_text())
    except (OSError, ValueError) as error:
        st.error(f'Unable to read results: {error}')
        st.stop()
    channels = overall.get('completed_channels', [])
    if not channels:
        st.warning('This run has no completed result yet.')
        st.stop()
    channel = st.selectbox('Channel', channels)
    st.caption('SMAP · P-1, S-1\n\nMSL · C-1')
    st.divider()
    st.markdown('<div class="sidebar-note">Explore forecasts, detection scores and labelled events. All metrics come from saved evaluations.</div>', unsafe_allow_html=True)

try:
    summary, metadata, arrays = load_artifacts(output, run_id, channel)
except (OSError, ValueError, KeyError) as error:
    st.error(f'Unable to load {channel}: {error}')
    st.stop()

st.markdown('<div class="eyebrow">TELEMETRY WORKBENCH</div>', unsafe_allow_html=True)
st.title(f'{channel} · {metadata["mission"]}')
st.markdown('<div class="channel-subtitle">Next-step forecasting and anomaly detection</div>', unsafe_allow_html=True)
st.caption(f'{len(arrays["index"]):,} observations · {summary["scored_points"]:,} evaluated · {len(metadata["intervals"])} expert events')
model = st.segmented_control('Detector', ['LSTM', 'Baseline'], default='LSTM') or 'LSTM'
kind = 'lstm' if model == 'LSTM' else 'baseline'
metrics = summary['metrics'][kind]
point, event = metrics['point'], metrics['event']
for column, label, value in zip(st.columns(6),
        ['Point precision', 'Point recall', 'Point F1', 'Event F1', 'False-positive points', 'Missed events'],
        [f'{point["precision"]:.1%}', f'{point["recall"]:.1%}', f'{point["f1"]:.3f}', f'{event["f1"]:.3f}', f'{point["fp"]:,}', str(event['fn'])]):
    column.metric(label, value)
st.caption(f'{point["fn"]:,} missed anomaly points · {event["fp"]} false detected events. Metrics cover the entire evaluated sequence.')

signal_tab, score_tab, compare_tab, training_tab = st.tabs(['Telemetry', 'Detection scores', 'Model comparison', 'Training'])
policy = summary.get('policies', {}).get(kind)
with signal_tab:
    left, right = st.columns([2, 3])
    focus = left.selectbox('Focus', ['Full sequence'] + [f'Expert event {i+1}' for i in range(len(metadata['intervals']))])
    bounds = (0, len(arrays['index'])-1)
    if focus != 'Full sequence':
        a, b = metadata['intervals'][int(focus.rsplit(' ', 1)[1])-1]
        bounds = (max(0, a-150), min(bounds[1], b+150))
    controls = right.columns(3)
    show_forecast = controls[0].toggle('Forecast', value=True)
    show_labels = controls[1].toggle('Expert labels', value=True)
    show_errors = controls[2].toggle('FP / FN markers', value=False)
    predicted_intervals = mask_to_intervals(arrays[f'{kind}_predicted'] & arrays['scored'])
    figure = telemetry_chart(arrays, kind, metadata['intervals'], predicted_intervals, bounds,
                             show_labels, show_forecast, revision=f'{run_id}-{channel}-{kind}-{focus}')
    if show_errors:
        for name, mask, color in [
            ('False positive', arrays['scored'] & ~arrays['truth'] & arrays[f'{kind}_predicted'], '#c45e49'),
            ('False negative', arrays['scored'] & arrays['truth'] & ~arrays[f'{kind}_predicted'], '#c68b27')]:
            figure.add_trace(go.Scatter(x=arrays['index'][mask], y=arrays['actual'][mask], mode='markers', name=name,
                                       marker=dict(size=4, color=color)), row=1, col=1)
    st.plotly_chart(figure, use_container_width=True, config=PLOT_CONFIG)
    st.caption('Amber intervals are expert labels; coral intervals are detected events. Shaded context at the start is excluded from evaluation.')

with score_tab:
    figure = go.Figure(go.Scatter(x=arrays['index'], y=arrays[f'{kind}_score'], name='EWMA error' if kind == 'lstm' else 'Rolling Z-score',
                                 line=dict(color=COLORS[kind], width=1.3)))
    figure.add_hline(y=summary['thresholds'][kind], line_dash='dash', line_color=COLORS['predicted'], annotation_text='Entry threshold')
    if policy:
        figure.add_hline(y=policy['lower'], line_dash='dot', line_color=COLORS['truth'], annotation_text='Release threshold')
    st.plotly_chart(style_chart(figure), use_container_width=True, config=PLOT_CONFIG)
    if kind == 'lstm':
        figure = go.Figure(go.Scatter(x=arrays['index'], y=arrays['raw_error'], name='Absolute prediction error',
                                     line=dict(color=COLORS['actual'], width=1)))
        st.plotly_chart(style_chart(figure, 230), use_container_width=True, config=PLOT_CONFIG)
        st.caption('Absolute error is measured in training-standardized telemetry units. EWMA smooths the error before thresholding.')
    if policy:
        st.caption(f'Confirm after {policy["enter_count"]} consecutive exceedances; release after {policy["release_count"]} low scores. Detection is causal, with no retrospective filling.')

with compare_tab:
    rows = []
    for ch in channels:
        record = json.loads((output / run_id / ch / 'summary.json').read_text())
        for detector, values in record['metrics'].items():
            p, e = values['point'], values['event']
            rows.append({'Channel': ch, 'Model': detector.upper(), 'Precision': p['precision'], 'Recall': p['recall'],
                         'Point F1': p['f1'], 'Event F1': e['f1'], 'FP points': p['fp'], 'FN points': p['fn'],
                         'False events': e['fp'], 'Missed events': e['fn']})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.subheader('Across all channels')
    for detector, values in overall['metrics'].items():
        st.write(f'**{detector.upper()}** · precision {values["point"]["precision"]:.1%} · recall {values["point"]["recall"]:.1%} · point F1 {values["point"]["f1"]:.3f} · event F1 {values["event"]["f1"]:.3f}')
    st.caption('Point metrics are unadjusted. Events use one-to-one interval overlaps; one long alarm cannot match several expert events.')

with training_tab:
    history = summary.get('history', [])
    if history:
        figure = go.Figure()
        for key, label, color in [('train_loss', 'Training', COLORS['actual']), ('validation_loss', 'Validation', COLORS['lstm'])]:
            figure.add_trace(go.Scatter(x=[r['epoch'] for r in history], y=[r[key] for r in history], name=label, line=dict(color=color)))
        figure = style_chart(figure)
        figure.update_xaxes(title_text='Epoch')
        figure.update_yaxes(title_text='Forecast MSE')
        st.plotly_chart(figure, use_container_width=True, config=PLOT_CONFIG)
    st.caption('The earliest 70% of training data fits the model and scaler, the next 15% selects the checkpoint, and the final 15% calibrates alert thresholds.')
    st.json({'training_observations': metadata['train_shape'][0], 'input_features': metadata['train_shape'][1],
             'best_epoch': summary.get('training', {}).get('best_epoch'), 'thresholds': summary['thresholds']})

st.download_button('Export channel metrics', json.dumps(summary['metrics'], indent=2), f'{channel}_metrics.json', mime='application/json')
st.caption('Exploratory benchmark results. Detection quality varies by channel; these scores do not establish operational reliability.')

import json
from pathlib import Path
from streamlit.testing.v1 import AppTest

DASHBOARD = str(Path(__file__).resolve().parents[1]/'app/dashboard.py')


def test_dashboard_empty_state(tmp_path,monkeypatch):
    monkeypatch.setenv('SPACECRAFT_OUTPUT_ROOT',str(tmp_path))
    app = AppTest.from_file(DASHBOARD).run(timeout=30)
    assert not app.exception
    assert 'No saved results' in app.info[0].value


def test_dashboard_pending_result(tmp_path,monkeypatch):
    directory = tmp_path/'pending'
    directory.mkdir()
    (directory/'aggregate.json').write_text(json.dumps({'completed_channels':[]}))
    monkeypatch.setenv('SPACECRAFT_OUTPUT_ROOT',str(tmp_path))
    app = AppTest.from_file(DASHBOARD).run(timeout=30)
    assert not app.exception
    assert 'no completed result' in app.warning[0].value


def test_dashboard_all_channels_and_detectors(monkeypatch):
    monkeypatch.delenv('SPACECRAFT_OUTPUT_ROOT',raising=False)
    app = AppTest.from_file(DASHBOARD).run(timeout=30)
    for channel in ['P-1','S-1','C-1']:
        app.sidebar.selectbox[1].set_value(channel).run(timeout=30)
        expected = json.loads((Path('demo/sample')/channel/'summary.json').read_text())
        for name,model in [('LSTM','lstm'),('Baseline','baseline')]:
            app.segmented_control[0].set_value(name).run(timeout=30)
            assert not app.exception
            assert app.metric[0].value==f'{expected["metrics"][model]["point"]["precision"]:.1%}'
            assert app.metric[4].value==f'{expected["metrics"][model]["point"]["fp"]:,}'


def test_display_controls_do_not_change_metrics(monkeypatch):
    monkeypatch.delenv('SPACECRAFT_OUTPUT_ROOT',raising=False)
    app = AppTest.from_file(DASHBOARD).run(timeout=30)
    before = [m.value for m in app.metric]
    next(x for x in app.selectbox if x.label=='Focus').set_value('Expert event 1').run(timeout=30)
    next(x for x in app.toggle if x.label=='Forecast').set_value(False).run(timeout=30)
    next(x for x in app.toggle if x.label=='FP / FN markers').set_value(True).run(timeout=30)
    assert not app.exception
    assert [m.value for m in app.metric]==before

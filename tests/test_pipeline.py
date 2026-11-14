import json
from pathlib import Path
import numpy as np
import pytest
import torch
from app.artifacts import load_artifacts
from src.config import load_config
from src.training.train import run_channel, build_aggregate, experiment_key, verify_result
from src.training import trainer


@pytest.fixture
def tiny_experiment(tmp_path):
    cfg = load_config('configs/default.yaml')
    cfg.update(channels=['P-1'], run_id='test', output_root=str(tmp_path/'outputs'))
    root = tmp_path/'raw'
    root.mkdir()
    cfg['data']['root'] = str(root)
    cfg['model'].update(sequence_length=10, hidden_size=4, num_layers=2)
    cfg['training'].update(epochs=2, batch_size=8, device='cpu', patience=3)
    cfg['detection'].update(baseline_window=10, ewma_span=3)
    (root/'labeled_anomalies.csv').write_text('chan_id,spacecraft,anomaly_sequences,class,num_values\nP-1,SMAP,"[[50, 55]]",point,80\n')
    for split, size in [('train',120),('test',80)]:
        (root/split).mkdir()
        t = np.arange(size,dtype=np.float32)
        np.save(root/split/'P-1.npy',np.stack([np.sin(t/10),(t%8==0).astype(np.float32)],axis=1))
    return cfg


def test_end_to_end_and_resume(tiny_experiment):
    cfg = tiny_experiment
    run_channel(cfg,'P-1')
    summary, _, arrays = load_artifacts(cfg['output_root'],'test','P-1')
    assert arrays['scored'].sum()==70
    assert np.isnan(arrays['lstm_forecast'][:10]).all()
    assert len(summary['history'])==2
    assert build_aggregate(cfg)['completed_channels']==['P-1']
    assert verify_result(cfg,'P-1',experiment_key(cfg,'P-1')[0])
    checkpoint = Path(cfg['output_root'])/'test/P-1/best.pt'
    timestamp = checkpoint.stat().st_mtime_ns
    run_channel(cfg,'P-1')
    assert checkpoint.stat().st_mtime_ns==timestamp
    artifact = checkpoint.parent/'predictions.npz'
    artifact.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):
        load_artifacts(cfg['output_root'],'test','P-1')


def test_epoch_checkpoint_restores_training(tiny_experiment,tmp_path,monkeypatch):
    cfg = tiny_experiment
    data = np.random.default_rng(42).normal(size=(100,2)).astype(np.float32)
    save = trainer.save_checkpoint
    first = tmp_path/'first'
    def interrupt(path,payload):
        save(path,payload)
        if path.name=='last.pt':
            raise RuntimeError('simulated interruption')
    with monkeypatch.context() as patch:
        patch.setattr(trainer,'save_checkpoint',interrupt)
        with pytest.raises(RuntimeError,match='simulated interruption'):
            trainer.train_model(data,70,85,cfg,first,'same-key')
    resumed, _, history, _ = trainer.train_model(data,70,85,cfg,first,'same-key')
    full, _, full_history, _ = trainer.train_model(data,70,85,cfg,tmp_path/'full','same-key')
    assert [row['epoch'] for row in history]==[1,2]
    assert history[-1]['train_loss']==pytest.approx(full_history[-1]['train_loss'])
    for name,value in resumed.state_dict().items():
        torch.testing.assert_close(value,full.state_dict()[name])


def test_resolved_json_preserves_configuration_numbers(tmp_path):
    cfg = load_config('configs/default.yaml')
    path = tmp_path/'run.json'
    path.write_text(json.dumps(cfg))
    assert load_config(path)==cfg

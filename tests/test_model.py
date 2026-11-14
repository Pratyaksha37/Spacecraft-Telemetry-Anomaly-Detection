import torch
from src.models.lstm_model import TelemetryLSTM
from src.training.trainer import save_checkpoint,select_device


def test_checkpoint_roundtrip(tmp_path):
    torch.set_num_threads(2)
    model = TelemetryLSTM(3,8,2,.3).eval()
    x = torch.rand(2,10,3)
    expected = model(x)
    path = tmp_path/'model.pt'
    save_checkpoint(path,{'state_dict':model.state_dict()})
    restored = TelemetryLSTM(3,8,2,.3).eval()
    restored.load_state_dict(torch.load(path,weights_only=True)['state_dict'])
    torch.testing.assert_close(expected,restored(x))
    assert str(select_device('cpu'))=='cpu'

import torch
from torch import nn
from torch.utils.data import Dataset
import numpy as np


class SequenceDataset(Dataset):
    """Store one 2D array, materializing only the current batch's historical windows."""
    def __init__(self, data: np.ndarray, window: int, start: int | None = None,
                 stop: int | None = None, target_column: int = 0, stride: int = 1):
        self.data = data
        self.window = window
        self.start = window if start is None else start
        self.stop = len(data) if stop is None else stop
        self.target_column = target_column
        self.stride = stride
        if window < 1 or stride < 1 or not window <= self.start < self.stop <= len(data):
            raise ValueError("Invalid window or target index range")

    def __len__(self):
        return len(range(self.start, self.stop, self.stride))

    def __getitem__(self, index):
        t = self.start + index * self.stride
        return torch.from_numpy(self.data[t - self.window:t]), torch.tensor(self.data[t, self.target_column])


class TelemetryLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 80, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, inputs):
        sequence, _ = self.lstm(inputs)
        return self.head(sequence[:, -1]).squeeze(-1)

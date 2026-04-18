"""Time-series sliding window dataset."""
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


class TimeSeriesDataset(Dataset):
    """Sliding window dataset for time-series forecasting.

    CRITICAL: the dataset provides raw (x, y) pairs only. Outcome computation
    is the model's responsibility (inside OutcomeAwareAttention), never here.
    """

    def __init__(self, data: np.ndarray, seq_len: int, pred_len: int):
        self.data = torch.FloatTensor(data)
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        return x, y

    def __len__(self) -> int:
        return len(self.data) - self.seq_len - self.pred_len + 1

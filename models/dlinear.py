"""DLinear: decomposition-linear baseline.

Note: DLinear is used WITHOUT RevIN, following the original implementation
by Zeng et al. (2023). All Transformer variants in this codebase use RevIN.
This is a deliberate choice for faithful reproduction; see the paper's
Discussion section for commentary on this design decision.
"""
import torch
import torch.nn as nn
from torch import Tensor


class MovingAvg(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        padding = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=padding)

    def forward(self, x: Tensor) -> Tensor:
        return self.avg(x.transpose(1, 2)).transpose(1, 2)


class DLinear(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, c_in: int, kernel_size: int = 25):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.decomp = MovingAvg(kernel_size)
        self.linear_trend = nn.Linear(seq_len, pred_len)
        self.linear_seasonal = nn.Linear(seq_len, pred_len)

    def forward(self, x: Tensor) -> Tensor:
        trend = self.decomp(x)
        seasonal = x - trend
        trend_out = self.linear_trend(trend.transpose(1, 2)).transpose(1, 2)
        seasonal_out = self.linear_seasonal(seasonal.transpose(1, 2)).transpose(1, 2)
        return trend_out + seasonal_out

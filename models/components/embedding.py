"""Input embedding and positional encoding for time-series Transformer."""
import math
import torch
import torch.nn as nn
from torch import Tensor


class InputEmbedding(nn.Module):
    """Linear projection from R^C to R^d_model."""
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.linear = nn.Linear(c_in, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, L, C] -> [B, L, d_model]."""
        return self.linear(x)


class SinusoidalPE(nn.Module):
    """Standard sinusoidal positional encoding (not learned)."""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, L, d_model] -> [B, L, d_model] + PE."""
        return x + self.pe[:, : x.size(1), :]

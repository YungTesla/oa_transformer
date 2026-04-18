"""Reversible Instance Normalization (RevIN).

Per-sample, per-channel normalization. Invertible for denormalization at output.
"""
import torch
import torch.nn as nn
from torch import Tensor


class RevIN(nn.Module):
    def __init__(self, num_channels: int, affine: bool = False, eps: float = 1e-5):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        if affine:
            self.weight = nn.Parameter(torch.ones(num_channels))
            self.bias = nn.Parameter(torch.zeros(num_channels))
        else:
            self.weight = None
            self.bias = None
        self._mean: Tensor | None = None
        self._std: Tensor | None = None

    def forward(self, x: Tensor) -> Tensor:
        """Normalize. x: [B, L, C] -> [B, L, C]."""
        self._mean = x.mean(dim=1, keepdim=True)
        self._std = x.std(dim=1, keepdim=True) + self.eps
        out = (x - self._mean) / self._std
        if self.weight is not None:
            out = out * self.weight + self.bias
        return out

    def inverse(self, x: Tensor) -> Tensor:
        """Denormalize using stored statistics. x: [B, H, C] -> [B, H, C]."""
        assert self._mean is not None, "Call forward() before inverse()"
        if self.weight is not None:
            x = (x - self.bias) / self.weight
        return x * self._std + self._mean

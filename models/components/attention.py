"""Multi-head attention modules: Vanilla (causal) and Outcome-Aware.

Design (preserves OV-circuit composition):
- V is recomputed PER LAYER from the current residual stream, not precomputed
  from the raw input. Each layer has its own W_V.
- For position j, V_j = W_V_l( mean_k(H^(l-1)_{j+1..j+k}) ) — mean-pool of the
  future residual-stream tokens, not of the raw input.
- Q, K as usual from the same residual stream.
- Outcome mask M[i, j] = 1 iff j + k <= i.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _future_mean_pool(x: Tensor, k: int) -> Tensor:
    """For each j, return mean of x[:, j+1:j+k+1].

    Zero-pads positions where j+k > L. Feature-dim agnostic.

    Args:
        x: [B, L, D]
        k: number of future tokens to average
    Returns:
        [B, L, D]
    """
    if k <= 0:
        raise ValueError(f"k must be >= 1 for outcome-aware attention, got {k}")
    x_padded = F.pad(x, (0, 0, 0, k), value=0.0)          # [B, L+k, D]
    x_shifted = x_padded[:, 1:, :]                          # [B, L+k-1, D]
    windows = x_shifted.unfold(1, k, 1)                     # [B, L, D, k]
    return windows.mean(dim=-1)                             # [B, L, D]


class VanillaAttention(nn.Module):
    """Standard multi-head causal self-attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, L, d_model] -> [B, L, d_model]."""
        B, L, _ = x.shape

        Q = self.W_Q(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)  # [B, H, L, d_k]
        K = self.W_K(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)  # [B, H, L, L]

        causal_mask = torch.tril(torch.ones(L, L, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        A = torch.softmax(scores, dim=-1)
        A = self.dropout(A)

        out = A @ V
        out = out.transpose(1, 2).reshape(B, L, -1)
        return self.W_O(out)


class OutcomeAwareAttention(nn.Module):
    """Per-layer outcome-aware attention.

    V is computed per layer from the current residual stream:
    V = W_V_l( future_mean_pool(h, k) )  with per-layer W_V.
    This preserves OV-circuit composition across layers.

    The outcome mask M[i, j] = 1 iff j + k <= i; the first k queries are
    blind (entire row masked) and get zeroed output both before and after
    W_O (the latter to block the bias leak).
    """

    def __init__(self, d_model: int, n_heads: int, k: int, dropout: float = 0.1, mask_type: str = "outcome"):
        super().__init__()
        assert d_model % n_heads == 0
        if mask_type not in {"outcome", "causal"}:
            raise ValueError(f"mask_type must be 'outcome' or 'causal', got {mask_type!r}")
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.k = k
        self.mask_type = mask_type
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)  # PER-LAYER
        self.W_O = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, L, d_model] — pre-normed residual stream."""
        B, L, _ = x.shape

        # Outcome V comes from the residual stream, not the raw input
        outcome_h = _future_mean_pool(x, self.k)                      # [B, L, d_model]

        Q = self.W_Q(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(outcome_h).view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)

        positions = torch.arange(L, device=x.device)
        if self.mask_type == "outcome":
            mask = positions.unsqueeze(0) + self.k <= positions.unsqueeze(1)  # j + k <= i
        else:  # causal: j <= i
            mask = positions.unsqueeze(0) <= positions.unsqueeze(1)

        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        blind = mask.sum(dim=-1) == 0
        # Fix blind rows: softmax over all -inf → NaN. Replace with 0 first.
        scores[:, :, blind, :] = 0.0

        A = torch.softmax(scores, dim=-1)
        A = self.dropout(A)

        out = A @ V
        out[:, :, blind, :] = 0.0
        out = out.transpose(1, 2).reshape(B, L, -1)
        out = self.W_O(out)
        # Zero again after W_O — bias term leaks otherwise
        out[:, blind, :] = 0.0
        return out

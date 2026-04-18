"""Lagged Transformer: vanilla + lagged features concatenated as input."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from models.components.revin import RevIN
from models.components.embedding import InputEmbedding, SinusoidalPE
from models.components.encoder import Encoder


class LaggedTransformer(nn.Module):
    """Vanilla Transformer with lagged features. Baseline for ablation."""

    def __init__(self, c_in: int, d_model: int, n_heads: int, n_layers: int, d_ff: int, dropout: float, k: int, pred_len: int, seq_len: int):
        super().__init__()
        self.c_in = c_in
        self.k = k
        self.pred_len = pred_len
        self.revin = RevIN(c_in)
        self.input_embedding = InputEmbedding(c_in * 2, d_model)
        self.pe = SinusoidalPE(d_model, max_len=seq_len + pred_len)
        self.encoder = Encoder(d_model, n_heads, d_ff, dropout, n_layers, use_outcome=False)
        self.projection = nn.Linear(d_model, pred_len * c_in)

    def forward(self, x: Tensor) -> Tensor:
        B, L, C = x.shape
        x_norm = self.revin(x)
        x_padded = F.pad(x_norm, (0, 0, 0, self.k), value=0.0)
        x_shifted = x_padded[:, 1:, :]
        windows = x_shifted.unfold(1, self.k, 1)
        lagged_means = windows.mean(dim=-1)
        x_aug = torch.cat([x_norm, lagged_means], dim=-1)
        x_emb = self.input_embedding(x_aug)
        x_emb = self.pe(x_emb)
        h = self.encoder(x_emb)
        pooled = h.mean(dim=1)
        out = self.projection(pooled)
        out = out.view(B, self.pred_len, self.c_in)
        out = self.revin.inverse(out)
        return out

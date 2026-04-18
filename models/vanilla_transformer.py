"""Vanilla Transformer for time-series forecasting."""
import torch.nn as nn
from torch import Tensor

from models.components.revin import RevIN
from models.components.embedding import InputEmbedding, SinusoidalPE
from models.components.encoder import Encoder


class VanillaTransformer(nn.Module):
    """Encoder-only Transformer with causal self-attention. Baseline model."""

    def __init__(self, c_in: int, d_model: int, n_heads: int, n_layers: int, d_ff: int, dropout: float, pred_len: int, seq_len: int):
        super().__init__()
        self.revin = RevIN(c_in)
        self.input_embedding = InputEmbedding(c_in, d_model)
        self.pe = SinusoidalPE(d_model, max_len=seq_len + pred_len)
        self.encoder = Encoder(d_model, n_heads, d_ff, dropout, n_layers, use_outcome=False)
        self.pred_len = pred_len
        self.c_in = c_in
        self.projection = nn.Linear(d_model, pred_len * c_in)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, L, C] -> [B, H, C]."""
        B, L, C = x.shape
        x_norm = self.revin(x)
        x_emb = self.input_embedding(x_norm)
        x_emb = self.pe(x_emb)
        h = self.encoder(x_emb)
        pooled = h.mean(dim=1)  # [B, d_model]
        out = self.projection(pooled)  # [B, pred_len * c_in]
        out = out.view(B, self.pred_len, self.c_in)
        out = self.revin.inverse(out)
        return out

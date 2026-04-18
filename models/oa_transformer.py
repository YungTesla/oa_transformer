"""Outcome-Aware Transformer for time-series forecasting.

V is recomputed per layer from the residual stream, with per-layer W_V.
This preserves OV-circuit composition (Elhage et al. 2021) across layers:
each layer's V reads enriched content produced by the previous layer's
attention + FFN, not the static raw input.
"""
import torch.nn as nn
from torch import Tensor

from models.components.revin import RevIN
from models.components.embedding import InputEmbedding, SinusoidalPE
from models.components.encoder import Encoder


class OATransformer(nn.Module):
    """Outcome-Aware Transformer

    Differences from vanilla:
    - Each attention layer computes V = W_V_l(mean_k(future residual-stream tokens)).
    - Attention uses the outcome mask: j + k <= i (stricter than vanilla causal).
    """

    def __init__(
        self,
        c_in: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        dropout: float,
        k: int,
        pred_len: int,
        seq_len: int,
        mask_type: str = "outcome",
    ):
        super().__init__()
        self.revin = RevIN(c_in)
        self.input_embedding = InputEmbedding(c_in, d_model)
        self.pe = SinusoidalPE(d_model, max_len=seq_len + pred_len)
        self.encoder = Encoder(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            n_layers=n_layers,
            use_outcome=True,
            k=k,
            mask_type=mask_type,
        )
        self.k = k
        self.pred_len = pred_len
        self.c_in = c_in
        self.mask_type = mask_type
        self.projection = nn.Linear(d_model, pred_len * c_in)

    def forward(self, x: Tensor) -> Tensor:
        B, L, C = x.shape
        x_norm = self.revin(x)
        h = self.pe(self.input_embedding(x_norm))
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        out = self.projection(pooled)
        out = out.view(B, self.pred_len, self.c_in)
        return self.revin.inverse(out)

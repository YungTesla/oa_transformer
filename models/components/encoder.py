"""Transformer encoder layer and stack.

In the outcome-aware design, the attention module computes V internally
from the residual stream, so EncoderLayer has no `v_outcome` plumbing.
"""
import torch.nn as nn
from torch import Tensor

from models.components.attention import VanillaAttention, OutcomeAwareAttention


class EncoderLayer(nn.Module):
    """Pre-norm encoder layer: LN -> Attention -> Residual -> LN -> FFN -> Residual."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        use_outcome: bool,
        k: int | None = None,
        mask_type: str = "outcome",
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.use_outcome = use_outcome

        if use_outcome:
            if k is None:
                raise ValueError("k must be provided when use_outcome=True")
            self.attn = OutcomeAwareAttention(d_model, n_heads, k=k, dropout=dropout, mask_type=mask_type)
        else:
            self.attn = VanillaAttention(d_model, n_heads, dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Encoder(nn.Module):
    """Stack of N encoder layers."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        n_layers: int,
        use_outcome: bool,
        k: int | None = None,
        mask_type: str = "outcome",
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                EncoderLayer(d_model, n_heads, d_ff, dropout, use_outcome, k=k, mask_type=mask_type)
                for _ in range(n_layers)
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

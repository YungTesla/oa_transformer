"""Model factory: build any model from a config dict."""
import torch.nn as nn

from models.vanilla_transformer import VanillaTransformer
from models.oa_transformer import OATransformer
from models.lagged_transformer import LaggedTransformer
from models.dlinear import DLinear
from utils.config import Config


def build_model(config: Config) -> nn.Module:
    common = dict(
        c_in=config.c_in,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
        dropout=config.dropout,
        pred_len=config.horizon,
        seq_len=config.seq_len,
    )

    if config.model == "vanilla":
        return VanillaTransformer(**common)
    elif config.model == "oa":
        return OATransformer(**common, k=config.k, mask_type=config.mask_type)
    elif config.model == "lagged":
        return LaggedTransformer(**common, k=config.k)
    elif config.model == "dlinear":
        return DLinear(seq_len=config.seq_len, pred_len=config.horizon, c_in=config.c_in)
    else:
        raise ValueError(f"Unknown model: {config.model}")

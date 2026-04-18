"""Experiment configuration: YAML loading + Ray Tune override merge."""
from __future__ import annotations

import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Config:
    # Model
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.1
    k: int = 16

    # Data
    seq_len: int = 336
    dataset: str = "ETTh1"
    c_in: int = 7

    # Training
    lr: float = 1e-4
    batch_size: int = 32
    epochs: int = 100
    patience: int = 10
    scheduler: str = "cosine"

    # Experiment
    model: str = "vanilla"
    mask_type: str = "outcome"
    horizon: int = 96
    seed: int = 42

    # MLflow
    tracking_uri: str = "http://mlflow.platform.svc.cluster.local:5000"
    experiment_name: str = "oa_transformer"

    # Dataset registry
    dataset_urls: dict = field(default_factory=lambda: {
        "ETTh1": {
            "url": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
            "c_in": 7,
        },
        "Electricity": {
            "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/00321/LD2011_2014.txt.zip",
            "c_in": 321,
        },
        "Exchange": {
            "url": "https://github.com/laiguokun/multivariate-time-series-data/raw/master/exchange_rate/exchange_rate.txt.gz",
            "c_in": 8,
        },
    })

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Load config from YAML, flattening nested structure."""
        with open(path) as f:
            raw = yaml.safe_load(f)

        flat: dict[str, Any] = {}
        for section in raw.values():
            if isinstance(section, dict):
                for key, val in section.items():
                    if key == "datasets":
                        flat["dataset_urls"] = val
                    else:
                        flat[key] = val

        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in flat.items() if k in known_fields}
        return cls(**filtered)

    def update(self, overrides: dict[str, Any]) -> None:
        """Merge Ray Tune trial config overrides."""
        for key, val in overrides.items():
            if hasattr(self, key):
                setattr(self, key, val)

        # Auto-set c_in from dataset registry
        if self.dataset in self.dataset_urls:
            self.c_in = self.dataset_urls[self.dataset]["c_in"]

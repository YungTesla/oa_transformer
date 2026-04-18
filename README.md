# oa_transformer

Outcome-aware attention for time-series forecasting. Four models
(`vanilla`, `oa`, `lagged`, `dlinear`) compared on ETTh1, Electricity, and
Exchange across four horizons and multiple seeds.

## Install

```
pip install -r requirements.txt
```

## Run

```
python main.py                                    # all experiments (344 trials)
python main.py --experiments ablation_k.yaml      # one experiment
python main.py --dry-run                          # print trial grid, no training
```

Datasets are downloaded on first use and cached in `data/`. Metrics are
logged to MLflow if the tracking URI in `configs/default.yaml` is
reachable; otherwise logging is silently disabled.

## Experiments

| File | Paper reference | Runs |
|------|-----------------|------|
| `main_table.yaml` | Table 1 | 240 |
| `ablation_k.yaml` | Figure 2 | 60 |
| `ablation_causal.yaml` | Table 3 | 20 |
| `ablation_capacity.yaml` | Table 4 | 24 |

The YAML files are the canonical, reviewer-readable form of every
experiment — inspect them to see the exact hyper-parameters of any run.

## Hardware & stack

All runs executed on a single-node K3s cluster (Ubuntu 24.04, Ryzen 7 3700X,
32 GB RAM, 1× NVIDIA RTX 3070 Ti, 8 GB VRAM), orchestrated with Ray and tracked with MLflow.

## Attribution

All model code (`models/`, `training/`, `data/`) written from scratch.
Architectural choices draw on: Li et al. 2019 (outcome-aware premise),
Kim et al. 2022 (RevIN), Zeng et al. 2023 (DLinear baseline).

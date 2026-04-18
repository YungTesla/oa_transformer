"""Run every experiment in `configs/` sequentially.

Expands each yaml's grid / configs / sizes into individual trials, trains each
one via the existing `train()` loop, and logs results to MLflow when reachable.
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data.dataset import TimeSeriesDataset
from data.download import get_dataset, normalize_data, split_data
from models.factory import build_model
from training.evaluate import evaluate
from training.trainer import train
from utils.config import Config

ROOT = Path(__file__).resolve().parent


EXPERIMENT_YAMLS = [
    "main_table.yaml",
    "ablation_k.yaml",
    "ablation_causal.yaml",
    "ablation_capacity.yaml",
]

_DATA_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def load_experiment(yaml_path: Path) -> tuple[dict, list[dict], str]:
    """Return (base_params, trial_overrides, experiment_name) for one yaml."""
    raw = yaml.safe_load(yaml_path.read_text())

    base: dict = {}
    for section_name in ("model", "data", "training", "mlflow"):
        section = raw.get(section_name)
        if isinstance(section, dict):
            base.update(section)

    if "configs" in raw:
        trials = [dict(c) for c in raw["configs"]]
    else:
        grid = raw.get("grid", {})
        keys = list(grid.keys())
        grid_combos = [dict(zip(keys, v)) for v in itertools.product(*grid.values())] or [{}]
        if "sizes" in raw:
            trials = []
            for size in raw["sizes"]:
                size_cfg = {k: v for k, v in size.items() if k != "name"}
                for combo in grid_combos:
                    trials.append({**size_cfg, **combo})
        else:
            trials = grid_combos

    exp_name = raw.get("experiment_name") or raw.get("experiment") or yaml_path.stem
    return base, trials, exp_name


def get_loaders(name: str, seq_len: int, pred_len: int, batch_size: int):
    if name not in _DATA_CACHE:
        tr, v, te = split_data(get_dataset(name))
        tr_n, v_n, te_n, _, _ = normalize_data(tr, v, te)
        _DATA_CACHE[name] = (tr_n, v_n, te_n)
    tr, v, te = _DATA_CACHE[name]
    return (
        DataLoader(TimeSeriesDataset(tr, seq_len, pred_len), batch_size=batch_size, shuffle=True),
        DataLoader(TimeSeriesDataset(v, seq_len, pred_len), batch_size=batch_size),
        DataLoader(TimeSeriesDataset(te, seq_len, pred_len), batch_size=batch_size),
    )


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_trial(config: Config, device: torch.device, mlflow_mod, exp_name: str) -> dict:
    set_seed(config.seed)
    train_loader, val_loader, test_loader = get_loaders(
        config.dataset, config.seq_len, config.horizon, config.batch_size
    )
    model = build_model(config).to(device)
    train(model, train_loader, val_loader, device, config.epochs, config.lr, config.patience)
    test_metrics = evaluate(model, test_loader, device)

    if mlflow_mod is not None:
        mlflow_mod.set_experiment(exp_name)
        with mlflow_mod.start_run():
            mlflow_mod.log_params({
                "model": config.model, "dataset": config.dataset, "horizon": config.horizon,
                "seed": config.seed, "d_model": config.d_model, "n_heads": config.n_heads,
                "n_layers": config.n_layers, "d_ff": config.d_ff, "k": config.k,
                "mask_type": config.mask_type, "lr": config.lr, "batch_size": config.batch_size,
            })
            mlflow_mod.log_metrics({"test_mse": test_metrics["mse"], "test_mae": test_metrics["mae"]})

    return test_metrics


def init_mlflow(tracking_uri: str):
    # Ping the server once so an unreachable tracking URI disables logging
    # cleanly instead of crashing inside the first trial.
    try:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.search_experiments(max_results=1)
        return mlflow
    except Exception as e:
        print(f"[mlflow] disabled — tracking server unreachable ({type(e).__name__})")
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", nargs="*", default=EXPERIMENT_YAMLS,
                        help="YAML filenames in configs/ to run (default: all).")
    parser.add_argument("--dry-run", action="store_true", help="Print trials without training.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    mlflow_mod = None if args.dry_run else init_mlflow(Config().tracking_uri)

    for yaml_name in args.experiments:
        yaml_path = ROOT / "configs" / yaml_name
        base, trials, exp_name = load_experiment(yaml_path)
        print(f"\n=== {yaml_name} — {len(trials)} trials → experiment '{exp_name}' ===")

        for i, trial in enumerate(trials, 1):
            if args.dry_run:
                print(f"  [{i}/{len(trials)}] {trial}")
                continue
            config = Config()
            config.update(base)
            config.update(trial)
            t0 = time.time()
            metrics = run_trial(config, device, mlflow_mod, exp_name)
            print(f"  [{i}/{len(trials)}] {config.model} {config.dataset} h={config.horizon} "
                  f"seed={config.seed} → mse={metrics['mse']:.4f} mae={metrics['mae']:.4f} "
                  f"({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()

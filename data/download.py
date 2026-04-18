"""Dataset download utilities."""
import os
import urllib.request
import zipfile
import gzip
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("data")


def download_etth1(data_dir: Path = DATA_DIR) -> np.ndarray:
    """Download ETTh1 and return as numpy array [T, 7]."""
    path = data_dir / "ETTh1.csv"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        url = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
        urllib.request.urlretrieve(url, path)
    df = pd.read_csv(path)
    return df.iloc[:, 1:].values.astype(np.float32)


def download_electricity(data_dir: Path = DATA_DIR) -> np.ndarray:
    """Download Electricity dataset and return as numpy array [T, 321].

    Uses the GitHub mirror from laiguokun (same source as Autoformer/PatchTST).
    UCI ML repository URL is unreliable (frequent 502 errors).
    """
    path = data_dir / "electricity.txt"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        url = "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/electricity/electricity.txt.gz"
        gz_path = data_dir / "electricity.txt.gz"
        urllib.request.urlretrieve(url, gz_path)
        with gzip.open(gz_path, "rb") as f_in, open(path, "wb") as f_out:
            f_out.write(f_in.read())
    return np.loadtxt(path, delimiter=",").astype(np.float32)


def download_exchange(data_dir: Path = DATA_DIR) -> np.ndarray:
    """Download Exchange-Rate dataset and return as numpy array [T, 8]."""
    path = data_dir / "exchange_rate.txt"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        url = "https://github.com/laiguokun/multivariate-time-series-data/raw/master/exchange_rate/exchange_rate.txt.gz"
        gz_path = data_dir / "exchange_rate.txt.gz"
        urllib.request.urlretrieve(url, gz_path)
        with gzip.open(gz_path, "rb") as f_in, open(path, "wb") as f_out:
            f_out.write(f_in.read())
    return np.loadtxt(path, delimiter=",").astype(np.float32)


def get_dataset(name: str, data_dir: Path = DATA_DIR) -> np.ndarray:
    """Download and return dataset by name."""
    downloaders = {
        "ETTh1": download_etth1,
        "Electricity": download_electricity,
        "Exchange": download_exchange,
    }
    if name not in downloaders:
        raise ValueError(f"Unknown dataset: {name}. Choose from {list(downloaders.keys())}")
    return downloaders[name](data_dir)


def split_data(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split data 6:2:2 chronologically."""
    n = len(data)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    return data[:train_end], data[train_end:val_end], data[val_end:]


def normalize_data(
    train: np.ndarray, val: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize using train-set statistics (per feature).

    Standard protocol used by PatchTST, DLinear, Autoformer, etc.
    All splits are normalized with train mean/std to prevent data leakage.

    Returns:
        (train_norm, val_norm, test_norm, mean, std)
    """
    mean = train.mean(axis=0, keepdims=True).astype(np.float32)  # [1, C]
    std = train.std(axis=0, keepdims=True).astype(np.float32) + 1e-8  # [1, C]
    return (
        (train - mean) / std,
        (val - mean) / std,
        (test - mean) / std,
        mean,
        std,
    )

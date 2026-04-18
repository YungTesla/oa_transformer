"""Model evaluation utilities."""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate(model: torch.nn.Module, dataloader: DataLoader, device: torch.device) -> dict[str, float]:
    """Evaluate model on dataloader, return MSE and MAE.

    Accumulates running sums of squared / absolute errors instead of
    materializing the full [N, H, C] prediction tensor. Memory is O(batch),
    not O(test_set). Required for large datasets; e.g. Electricity with
    C=321 at H=720 would otherwise need ~8 GB just for preds+trues and
    OOM-kill the worker.
    """
    model.eval()
    total_se = 0.0
    total_ae = 0.0
    total_n = 0

    for x, y in dataloader:
        x = x.to(device)
        pred = model(x).cpu()
        total_se += F.mse_loss(pred, y, reduction="sum").item()
        total_ae += F.l1_loss(pred, y, reduction="sum").item()
        total_n += pred.numel()

    return {"mse": total_se / total_n, "mae": total_ae / total_n}

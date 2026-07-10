from __future__ import annotations

from typing import Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .utils import masked_mae, masked_mse, regression_metrics


def make_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, mae_weight: float) -> torch.Tensor:
    mse = masked_mse(pred, target, mask)
    mae = masked_mae(pred, target, mask)
    return mse + mae_weight * mae


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    mae_weight: float,
    grad_clip: float,
    amp: bool,
    desc: str = "train",
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    sums = {"mse": 0.0, "rmse": 0.0, "mae": 0.0}
    n = 0
    for batch in tqdm(loader, desc=desc, leave=False):
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            pred = model(x)
            loss = make_loss(pred, y, mask, mae_weight)
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        metrics = regression_metrics(pred.detach(), y, mask)
        total_loss += float(loss.detach().cpu())
        for k in sums:
            sums[k] += metrics[k]
        n += 1
    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["loss"] = total_loss / max(n, 1)
    return out


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    mae_weight: float,
    split: str = "val",
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    sums = {"mse": 0.0, "rmse": 0.0, "mae": 0.0}
    n = 0
    for batch in tqdm(loader, desc=split, leave=False):
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        pred = model(x)
        loss = make_loss(pred, y, mask, mae_weight)
        metrics = regression_metrics(pred, y, mask)
        total_loss += float(loss.detach().cpu())
        for k in sums:
            sums[k] += metrics[k]
        n += 1
    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["loss"] = total_loss / max(n, 1)
    return out

from __future__ import annotations

from itertools import islice
from typing import Any, Dict, Iterable, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .forecast_task import SSTForecastTask
from .losses import LossAccumulator, masked_regression_loss
from .metrics import MaskedRegressionAccumulator


def _limited_batches(loader: DataLoader, max_batches: Optional[int]) -> tuple[Iterable, int]:
    if max_batches is None:
        return loader, len(loader)
    total = min(len(loader), int(max_batches))
    return islice(loader, total), total


def _finalize_epoch(
    objective: LossAccumulator,
    physical: MaskedRegressionAccumulator,
    mae_weight: float,
) -> Dict[str, Any]:
    loss_metrics = objective.compute(mae_weight=mae_weight)
    physical_metrics = physical.compute()
    return {
        **loss_metrics,
        "physical": physical_metrics,
    }


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    task: SSTForecastTask,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    pred_len: int,
    mae_weight: float,
    grad_clip: float,
    amp_enabled: bool,
    description: str,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    model.train()
    objective = LossAccumulator()
    physical = MaskedRegressionAccumulator(pred_len=pred_len)
    batches, total = _limited_batches(loader, max_batches)
    progress = tqdm(batches, total=total, desc=description, unit="batch", leave=False)
    for batch in progress:
        prepared = task.prepare_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            raw_output = model(prepared["model_input"])
            normalized_prediction = raw_output.unsqueeze(2)
            loss = masked_regression_loss(
                normalized_prediction,
                prepared["model_target"],
                prepared["ocean_mask"],
                mae_weight=mae_weight,
            )
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        objective.update(
            normalized_prediction,
            prepared["model_target"],
            prepared["ocean_mask"],
        )
        with torch.no_grad():
            prediction_sst = task.decode_prediction(raw_output, prepared)
        physical.update(
            prediction_sst,
            prepared["future_sst"],
            prepared["ocean_mask"],
        )
        progress.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}")
    return _finalize_epoch(objective, physical, mae_weight)


@torch.no_grad()
def evaluate_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    task: SSTForecastTask,
    device: torch.device,
    pred_len: int,
    mae_weight: float,
    amp_enabled: bool,
    description: str,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    model.eval()
    objective = LossAccumulator()
    physical = MaskedRegressionAccumulator(pred_len=pred_len)
    batches, total = _limited_batches(loader, max_batches)
    progress = tqdm(batches, total=total, desc=description, unit="batch", leave=False)
    for batch in progress:
        prepared = task.prepare_batch(batch, device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            raw_output = model(prepared["model_input"])
            normalized_prediction = raw_output.unsqueeze(2)
            loss = masked_regression_loss(
                normalized_prediction,
                prepared["model_target"],
                prepared["ocean_mask"],
                mae_weight=mae_weight,
            )
        objective.update(
            normalized_prediction,
            prepared["model_target"],
            prepared["ocean_mask"],
        )
        prediction_sst = task.decode_prediction(raw_output, prepared)
        physical.update(
            prediction_sst,
            prepared["future_sst"],
            prepared["ocean_mask"],
        )
        progress.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}")
    return _finalize_epoch(objective, physical, mae_weight)

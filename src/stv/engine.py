from __future__ import annotations

from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .utils import masked_mae, masked_mse, regression_metrics


def _grad_x(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    out[..., 1:-1] = (x[..., 2:] - x[..., :-2]) * 0.5
    out[..., 0] = x[..., 1] - x[..., 0]
    out[..., -1] = x[..., -1] - x[..., -2]
    return out


def _grad_y(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    out[..., 1:-1, :] = (x[..., 2:, :] - x[..., :-2, :]) * 0.5
    out[..., 0, :] = x[..., 1, :] - x[..., 0, :]
    out[..., -1, :] = x[..., -1, :] - x[..., -2, :]
    return out


def _weighted_masked_mean(values: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    weight = weight.to(dtype=values.dtype)
    mask = mask.to(dtype=values.dtype)
    denom = (mask * weight).sum().clamp_min(1e-6)
    return (values * mask * weight).sum() / denom


def make_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    mae_weight: float,
    last_sst: Optional[torch.Tensor] = None,
    tendency_weight: float = 0.0,
    tendency_threshold: float = 0.5,
    gradient_weight: float = 0.0,
    components: Optional[Dict[str, torch.Tensor]] = None,
    signed_odam_reg_weight: float = 0.0,
    weak_contribution_weight: float = 0.0,
    signed_odam_threshold: float = 0.5,
    weak_tendency_threshold: float = 0.2,
) -> torch.Tensor:
    weight = torch.ones_like(target)
    if tendency_weight > 0 and last_sst is not None:
        if last_sst.ndim == 3:
            last_sst = last_sst[:, None]
        tendency = (target - last_sst[:, None]).abs()
        scale = (tendency / max(float(tendency_threshold), 1e-6)).clamp(max=1.0)
        weight = weight + float(tendency_weight) * scale

    mse = _weighted_masked_mean((pred - target).square(), mask, weight)
    mae = _weighted_masked_mean((pred - target).abs(), mask, weight)
    if tendency_weight <= 0:
        mse = masked_mse(pred, target, mask)
        mae = masked_mae(pred, target, mask)
    loss = mse + mae_weight * mae

    if gradient_weight > 0:
        grad_err_x = (_grad_x(pred) - _grad_x(target)).abs()
        grad_err_y = (_grad_y(pred) - _grad_y(target)).abs()
        grad_loss = _weighted_masked_mean(grad_err_x + grad_err_y, mask, weight)
        loss = loss + float(gradient_weight) * grad_loss

    if components is not None and last_sst is not None:
        if last_sst.ndim == 3:
            last_sst = last_sst[:, None]
        tendency = target - last_sst[:, None]
        valid = mask > 0
        if signed_odam_reg_weight > 0 and "warm_contribution" in components and "cool_contribution" in components:
            warm = components["warm_contribution"]
            cool = components["cool_contribution"]
            strong_warming = valid & (tendency >= float(signed_odam_threshold))
            strong_cooling = valid & (tendency <= -float(signed_odam_threshold))
            reg = pred.new_tensor(0.0)
            if strong_warming.any():
                reg = reg + masked_mae(cool, torch.zeros_like(cool), strong_warming.to(dtype=mask.dtype))
            if strong_cooling.any():
                reg = reg + masked_mae(warm, torch.zeros_like(warm), strong_cooling.to(dtype=mask.dtype))
            loss = loss + float(signed_odam_reg_weight) * reg
        if weak_contribution_weight > 0 and "odam_contribution" in components:
            weak = valid & (tendency.abs() < float(weak_tendency_threshold))
            if weak.any():
                weak_reg = masked_mae(components["odam_contribution"], torch.zeros_like(components["odam_contribution"]), weak.to(dtype=mask.dtype))
                loss = loss + float(weak_contribution_weight) * weak_reg
    return loss


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    mae_weight: float,
    grad_clip: float,
    amp: bool,
    tendency_weight: float = 0.0,
    tendency_threshold: float = 0.5,
    gradient_weight: float = 0.0,
    signed_odam_reg_weight: float = 0.0,
    weak_contribution_weight: float = 0.0,
    signed_odam_threshold: float = 0.5,
    weak_tendency_threshold: float = 0.2,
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
        last_sst = batch.get("last_sst")
        if last_sst is not None:
            last_sst = last_sst.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            need_components = signed_odam_reg_weight > 0 or weak_contribution_weight > 0
            out = model(x, last_sst=last_sst, return_components=need_components)
            components = out if isinstance(out, dict) else None
            pred = out["pred"] if isinstance(out, dict) else out
            loss = make_loss(
                pred,
                y,
                mask,
                mae_weight,
                last_sst=last_sst,
                tendency_weight=tendency_weight,
                tendency_threshold=tendency_threshold,
                gradient_weight=gradient_weight,
                components=components,
                signed_odam_reg_weight=signed_odam_reg_weight,
                weak_contribution_weight=weak_contribution_weight,
                signed_odam_threshold=signed_odam_threshold,
                weak_tendency_threshold=weak_tendency_threshold,
            )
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
    tendency_weight: float = 0.0,
    tendency_threshold: float = 0.5,
    gradient_weight: float = 0.0,
    signed_odam_reg_weight: float = 0.0,
    weak_contribution_weight: float = 0.0,
    signed_odam_threshold: float = 0.5,
    weak_tendency_threshold: float = 0.2,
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
        last_sst = batch.get("last_sst")
        if last_sst is not None:
            last_sst = last_sst.to(device, non_blocking=True)
        need_components = signed_odam_reg_weight > 0 or weak_contribution_weight > 0
        out = model(x, last_sst=last_sst, return_components=need_components)
        components = out if isinstance(out, dict) else None
        pred = out["pred"] if isinstance(out, dict) else out
        loss = make_loss(
            pred,
            y,
            mask,
            mae_weight,
            last_sst=last_sst,
            tendency_weight=tendency_weight,
            tendency_threshold=tendency_threshold,
            gradient_weight=gradient_weight,
            components=components,
            signed_odam_reg_weight=signed_odam_reg_weight,
            weak_contribution_weight=weak_contribution_weight,
            signed_odam_threshold=signed_odam_threshold,
            weak_tendency_threshold=weak_tendency_threshold,
        )
        metrics = regression_metrics(pred, y, mask)
        total_loss += float(loss.detach().cpu())
        for k in sums:
            sums[k] += metrics[k]
        n += 1
    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["loss"] = total_loss / max(n, 1)
    return out

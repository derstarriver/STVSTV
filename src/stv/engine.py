from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F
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
    amplitude_loss_weight: float = 0.0,
    amplitude_loss_threshold: float = 0.5,
    weak_amplitude_suppression_weight: float = 0.0,
    weak_amplitude_threshold: float = 0.2,
    cooling_gate_supervision_weight: float = 0.0,
    cooling_gate_threshold: float = 0.5,
    cooling_warming_protection_weight: float = 0.0,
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

    if last_sst is not None and (amplitude_loss_weight > 0 or weak_amplitude_suppression_weight > 0):
        if last_sst.ndim == 3:
            last_sst = last_sst[:, None]
        tendency = target - last_sst[:, None]
        pred_tendency = pred - last_sst[:, None]
        valid = mask > 0
        if amplitude_loss_weight > 0:
            strong = valid & (tendency.abs() >= float(amplitude_loss_threshold))
            if strong.any():
                amp_err = (pred_tendency.abs() - tendency.abs()).abs()
                amp_loss = masked_mae(amp_err, torch.zeros_like(amp_err), strong.to(dtype=mask.dtype))
                loss = loss + float(amplitude_loss_weight) * amp_loss
        if weak_amplitude_suppression_weight > 0:
            weak = valid & (tendency.abs() < float(weak_amplitude_threshold))
            if weak.any():
                weak_excess = (pred_tendency.abs() - float(weak_amplitude_threshold)).clamp_min(0.0)
                weak_loss = masked_mae(weak_excess, torch.zeros_like(weak_excess), weak.to(dtype=mask.dtype))
                loss = loss + float(weak_amplitude_suppression_weight) * weak_loss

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
        if "cooling_proxy_gate" in components and (
            cooling_gate_supervision_weight > 0 or cooling_warming_protection_weight > 0
        ):
            gate = components["cooling_proxy_gate"]
            gate_logit = components.get("cooling_proxy_gate_logit")
            correction = components.get("cooling_proxy_correction")
            strong_cooling = valid & (tendency <= -float(cooling_gate_threshold))
            strong_warming = valid & (tendency >= float(cooling_gate_threshold))
            if cooling_gate_supervision_weight > 0:
                gate_mask = (strong_cooling | strong_warming).to(dtype=mask.dtype)
                if bool(gate_mask.any()):
                    gate_target = strong_cooling.to(dtype=gate.dtype)
                    if gate_logit is not None:
                        gate_loss = F.binary_cross_entropy_with_logits(gate_logit, gate_target, reduction="none")
                    else:
                        gate_prob = gate.float().clamp(1e-5, 1.0 - 1e-5)
                        gate_target_f = gate_target.float()
                        gate_loss = -(gate_target_f * torch.log(gate_prob) + (1.0 - gate_target_f) * torch.log1p(-gate_prob))
                    loss = loss + float(cooling_gate_supervision_weight) * _weighted_masked_mean(
                        gate_loss,
                        gate_mask,
                        torch.ones_like(gate_loss),
                    )
            if cooling_warming_protection_weight > 0 and correction is not None and strong_warming.any():
                warming_penalty = (-correction).clamp_min(0.0)
                loss = loss + float(cooling_warming_protection_weight) * masked_mae(
                    warming_penalty,
                    torch.zeros_like(warming_penalty),
                    strong_warming.to(dtype=mask.dtype),
                )
    return loss


def _batch_context(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    keys = (
        "target_doy_sin",
        "target_doy_cos",
        "target_month_sin",
        "target_month_cos",
        "lead_norm",
        "future_forcing",
    )
    return {key: batch[key].to(device, non_blocking=True) for key in keys if key in batch}


def _model_forward(
    model: torch.nn.Module,
    x: torch.Tensor,
    last_sst: Optional[torch.Tensor],
    return_components: bool,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor | Dict[str, torch.Tensor]:
    if bool(getattr(model, "uses_batch_context", False)):
        return model(
            x,
            last_sst=last_sst,
            return_components=return_components,
            batch_context=_batch_context(batch, device),
        )
    return model(x, last_sst=last_sst, return_components=return_components)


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
    amplitude_loss_weight: float = 0.0,
    amplitude_loss_threshold: float = 0.5,
    weak_amplitude_suppression_weight: float = 0.0,
    weak_amplitude_threshold: float = 0.2,
    cooling_gate_supervision_weight: float = 0.0,
    cooling_gate_threshold: float = 0.5,
    cooling_warming_protection_weight: float = 0.0,
    accumulation_steps: int = 1,
    desc: str = "train",
) -> Dict[str, float]:
    model.train()
    accumulation_steps = max(int(accumulation_steps), 1)
    total_loss = 0.0
    sums = {"mse": 0.0, "rmse": 0.0, "mae": 0.0}
    n = 0
    total_batches = len(loader)
    optimizer.zero_grad(set_to_none=True)
    for step_idx, batch in enumerate(tqdm(loader, desc=desc, leave=False), start=1):
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        last_sst = batch.get("last_sst")
        if last_sst is not None:
            last_sst = last_sst.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp):
            need_components = (
                signed_odam_reg_weight > 0
                or weak_contribution_weight > 0
                or cooling_gate_supervision_weight > 0
                or cooling_warming_protection_weight > 0
            )
            out = _model_forward(model, x, last_sst, need_components, batch, device)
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
                amplitude_loss_weight=amplitude_loss_weight,
                amplitude_loss_threshold=amplitude_loss_threshold,
                weak_amplitude_suppression_weight=weak_amplitude_suppression_weight,
                weak_amplitude_threshold=weak_amplitude_threshold,
                cooling_gate_supervision_weight=cooling_gate_supervision_weight,
                cooling_gate_threshold=cooling_gate_threshold,
                cooling_warming_protection_weight=cooling_warming_protection_weight,
            )
        group_start = ((step_idx - 1) // accumulation_steps) * accumulation_steps + 1
        group_end = min(group_start + accumulation_steps - 1, total_batches)
        group_size = group_end - group_start + 1
        scaler.scale(loss / group_size).backward()
        if step_idx == group_end:
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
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
    amplitude_loss_weight: float = 0.0,
    amplitude_loss_threshold: float = 0.5,
    weak_amplitude_suppression_weight: float = 0.0,
    weak_amplitude_threshold: float = 0.2,
    cooling_gate_supervision_weight: float = 0.0,
    cooling_gate_threshold: float = 0.5,
    cooling_warming_protection_weight: float = 0.0,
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
        need_components = (
            signed_odam_reg_weight > 0
            or weak_contribution_weight > 0
            or cooling_gate_supervision_weight > 0
            or cooling_warming_protection_weight > 0
        )
        out = _model_forward(model, x, last_sst, need_components, batch, device)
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
            amplitude_loss_weight=amplitude_loss_weight,
            amplitude_loss_threshold=amplitude_loss_threshold,
            weak_amplitude_suppression_weight=weak_amplitude_suppression_weight,
            weak_amplitude_threshold=weak_amplitude_threshold,
            cooling_gate_supervision_weight=cooling_gate_supervision_weight,
            cooling_gate_threshold=cooling_gate_threshold,
            cooling_warming_protection_weight=cooling_warming_protection_weight,
        )
        metrics = regression_metrics(pred, y, mask)
        total_loss += float(loss.detach().cpu())
        for k in sums:
            sums[k] += metrics[k]
        n += 1
    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["loss"] = total_loss / max(n, 1)
    return out

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch


def broadcast_ocean_mask(mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if mask.ndim == 2:
        mask = mask[None, None, None]
    elif mask.ndim == 3:
        mask = mask[None, None]
    elif mask.ndim == 4:
        mask = mask[:, None]
    elif mask.ndim != 5:
        raise ValueError(f"Unsupported ocean mask shape: {tuple(mask.shape)}")
    try:
        return torch.broadcast_to(mask, reference.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"Mask shape {tuple(mask.shape)} cannot broadcast to {tuple(reference.shape)}"
        ) from exc


def masked_regression_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    ocean_mask: torch.Tensor,
    mae_weight: float = 0.0,
) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction shape {tuple(prediction.shape)} differs from target {tuple(target.shape)}"
        )
    valid = broadcast_ocean_mask(ocean_mask, prediction) > 0
    valid = valid & torch.isfinite(prediction) & torch.isfinite(target)
    weights = valid.to(dtype=prediction.dtype)
    count = weights.sum().clamp_min(1.0)
    error = prediction - target
    mse = (error.square() * weights).sum() / count
    if mae_weight <= 0:
        return mse
    mae = (error.abs() * weights).sum() / count
    return mse + float(mae_weight) * mae


@dataclass
class LossAccumulator:
    sse: float = 0.0
    sae: float = 0.0
    count: int = 0

    def update(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        ocean_mask: torch.Tensor,
    ) -> None:
        valid = broadcast_ocean_mask(ocean_mask, prediction) > 0
        valid = valid & torch.isfinite(prediction) & torch.isfinite(target)
        error = prediction.detach() - target.detach()
        weights = valid.to(dtype=error.dtype)
        self.sse += float((error.square() * weights).sum().cpu())
        self.sae += float((error.abs() * weights).sum().cpu())
        self.count += int(valid.sum().cpu())

    def compute(self, mae_weight: float) -> Dict[str, float | int]:
        if self.count <= 0:
            raise ValueError("No valid values were accumulated for the loss")
        mse = self.sse / self.count
        mae = self.sae / self.count
        return {
            "count": self.count,
            "normalized_mse": mse,
            "normalized_mae": mae,
            "loss": mse + float(mae_weight) * mae,
        }

from __future__ import annotations

from typing import Any, Dict

import torch

from .normalization import SSTNormalization


class SSTForecastTask:
    """Prepare model tensors and decode Direct/TS outputs to physical SST."""

    MODES = {"direct", "ts_conversion"}

    def __init__(self, mode: str, normalization: SSTNormalization) -> None:
        self.mode = str(mode)
        if self.mode not in self.MODES:
            raise ValueError(f"Unsupported task mode {self.mode!r}; choices={sorted(self.MODES)}")
        self.normalization = normalization

    @staticmethod
    def _masked(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        spatial_mask = mask > 0
        while spatial_mask.ndim < values.ndim:
            spatial_mask = spatial_mask.unsqueeze(1)
        return torch.where(spatial_mask, values, torch.zeros_like(values))

    def prepare_batch(
        self,
        batch: Dict[str, Any],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        history = batch["sst_history"].to(device, non_blocking=True)
        history_delta = batch["sst_delta_history"].to(device, non_blocking=True)
        future = batch["sst_future"].to(device, non_blocking=True)
        future_delta = batch["sst_delta_future"].to(device, non_blocking=True)
        mask = batch["ocean_mask"].to(device, non_blocking=True)

        if self.mode == "direct":
            model_input = self.normalization.normalize_absolute(history)
            model_target = self.normalization.normalize_absolute(future)
        else:
            model_input = self.normalization.normalize_delta(history_delta)
            model_target = self.normalization.normalize_delta(future_delta)
        model_input = self._masked(model_input, mask).squeeze(2)
        model_target = self._masked(model_target, mask)
        return {
            "model_input": model_input,
            "model_target": model_target,
            "future_sst": future,
            "last_sst": history[:, -1:],
            "ocean_mask": mask,
        }

    def decode_prediction(
        self,
        raw_output: torch.Tensor,
        prepared: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if raw_output.ndim != 4:
            raise ValueError(f"Model output must be [B,L,H,W], received {tuple(raw_output.shape)}")
        normalized = raw_output.unsqueeze(2)
        if self.mode == "direct":
            prediction = self.normalization.denormalize_absolute(normalized)
        else:
            delta = self.normalization.denormalize_delta(normalized)
            prediction = prepared["last_sst"] + torch.cumsum(delta, dim=1)
        return self._masked(prediction, prepared["ocean_mask"])

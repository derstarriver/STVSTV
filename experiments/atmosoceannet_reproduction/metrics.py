from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch


class MaskedRegressionAccumulator:
    """Accumulate pooled SST errors over samples, leads, and ocean pixels.

    Metrics are calculated from global error sums instead of averaging batch
    metrics. This keeps the result independent of batch size and final-batch
    length.
    """

    def __init__(self, pred_len: int) -> None:
        self.pred_len = int(pred_len)
        if self.pred_len < 1:
            raise ValueError("pred_len must be >= 1")
        self.lead_sse = np.zeros(self.pred_len, dtype=np.float64)
        self.lead_sae = np.zeros(self.pred_len, dtype=np.float64)
        self.lead_error_sum = np.zeros(self.pred_len, dtype=np.float64)
        self.lead_count = np.zeros(self.pred_len, dtype=np.int64)
        self.num_samples = 0
        self.num_batches = 0

    @staticmethod
    def _normalize_mask(mask: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        if mask.ndim == 2:
            mask = mask[None, None, None, :, :]
        elif mask.ndim == 3:
            mask = mask[None, None, :, :, :]
        elif mask.ndim == 4:
            mask = mask[:, None, :, :, :]
        elif mask.ndim != 5:
            raise ValueError(
                f"mask must have 2, 3, 4, or 5 dimensions; received shape={tuple(mask.shape)}"
            )
        try:
            return torch.broadcast_to(mask, prediction.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} cannot broadcast to "
                f"prediction shape {tuple(prediction.shape)}"
            ) from exc

    def update(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        ocean_mask: torch.Tensor,
    ) -> None:
        if prediction.shape != target.shape:
            raise ValueError(
                f"prediction shape {tuple(prediction.shape)} differs from "
                f"target shape {tuple(target.shape)}"
            )
        if prediction.ndim != 5:
            raise ValueError(
                "prediction and target must use [batch, lead, channel, height, width]; "
                f"received shape={tuple(prediction.shape)}"
            )
        if prediction.shape[1] != self.pred_len:
            raise ValueError(
                f"prediction has {prediction.shape[1]} leads; expected {self.pred_len}"
            )
        if prediction.shape[2] != 1:
            raise ValueError(
                f"SST evaluation expects one channel; received {prediction.shape[2]}"
            )

        mask = self._normalize_mask(ocean_mask, prediction) > 0
        valid = mask & torch.isfinite(prediction) & torch.isfinite(target)
        error = prediction.to(torch.float64) - target.to(torch.float64)
        weights = valid.to(torch.float64)
        reduce_dims = (0, 2, 3, 4)

        self.lead_sse += (
            (error.square() * weights).sum(dim=reduce_dims).detach().cpu().numpy()
        )
        self.lead_sae += (
            (error.abs() * weights).sum(dim=reduce_dims).detach().cpu().numpy()
        )
        self.lead_error_sum += (
            (error * weights).sum(dim=reduce_dims).detach().cpu().numpy()
        )
        self.lead_count += valid.sum(dim=reduce_dims).detach().cpu().numpy().astype(np.int64)
        self.num_samples += int(prediction.shape[0])
        self.num_batches += 1

    @staticmethod
    def _metric_row(sse: float, sae: float, error_sum: float, count: int) -> Dict[str, Any]:
        if count <= 0:
            raise ValueError("Cannot calculate metrics without valid ocean pixels")
        mse = float(sse / count)
        return {
            "count": int(count),
            "mse_C2": mse,
            "rmse_C": float(np.sqrt(mse)),
            "mae_C": float(sae / count),
            "bias_C": float(error_sum / count),
        }

    def compute(self) -> Dict[str, Any]:
        if self.num_batches == 0:
            raise ValueError("No batches were accumulated")
        if np.any(self.lead_count <= 0):
            missing = (np.flatnonzero(self.lead_count <= 0) + 1).tolist()
            raise ValueError(f"No valid ocean pixels for lead days: {missing}")

        lead_day = []
        for lead_index in range(self.pred_len):
            row = self._metric_row(
                self.lead_sse[lead_index],
                self.lead_sae[lead_index],
                self.lead_error_sum[lead_index],
                int(self.lead_count[lead_index]),
            )
            row["lead_day"] = lead_index + 1
            lead_day.append(row)

        overall = self._metric_row(
            float(self.lead_sse.sum()),
            float(self.lead_sae.sum()),
            float(self.lead_error_sum.sum()),
            int(self.lead_count.sum()),
        )
        paper_table_average = {
            "rmse_C": float(np.mean([row["rmse_C"] for row in lead_day])),
            "mae_C": float(np.mean([row["mae_C"] for row in lead_day])),
            "bias_C": float(np.mean([row["bias_C"] for row in lead_day])),
            "definition": "arithmetic_mean_of_lead_day_metrics",
        }
        return {
            "aggregation": "pooled_valid_ocean_pixels",
            "num_samples": int(self.num_samples),
            "num_batches": int(self.num_batches),
            "overall": overall,
            "paper_table_average": paper_table_average,
            "lead_day": lead_day,
        }

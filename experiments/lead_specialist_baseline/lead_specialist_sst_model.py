from __future__ import annotations

from typing import Dict, List, Sequence

import torch
from torch import nn

from src.stv.unet_model import TemporalUNetBackbone


def _as_int_list(values: Sequence[int] | int, length: int, name: str) -> List[int]:
    if isinstance(values, int):
        return [int(values) for _ in range(length)]
    out = [int(v) for v in values]
    if not out:
        raise ValueError(f"{name} must not be empty.")
    while len(out) < length:
        out.append(out[-1])
    return out[:length]


def _as_mode_list(values: Sequence[str]) -> List[str]:
    out = [str(v) for v in values]
    if len(out) != 3:
        raise ValueError(f"Each lead specialist stage expects exactly 3 temporal modes, got {values}.")
    return out


class StageDeltaHead(nn.Module):
    def __init__(self, in_channels: int, stage_len: int, dropout: float) -> None:
        super().__init__()
        hidden = max(int(in_channels), 16)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout2d(float(dropout)),
            nn.Conv2d(hidden, stage_len, kernel_size=1),
        )
        final = self.net[-1]
        if isinstance(final, nn.Conv2d):
            nn.init.trunc_normal_(final.weight, std=1e-3)
            nn.init.zeros_(final.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LeadSpecialistStage(nn.Module):
    """One lead-range specialist subnetwork.

    Each stage owns a separate Temporal U-Net backbone and only predicts its
    assigned lead range. This is intentionally different from a shared 7-day
    decoder: day5-day7 can receive its own capacity and gradients.
    """

    def __init__(
        self,
        in_channels: int,
        stage_len: int,
        base_dim: int,
        dropout: float,
        temporal_modes: Sequence[str],
        use_state_fusion: bool,
    ) -> None:
        super().__init__()
        self.stage_len = int(stage_len)
        self.use_state_fusion = bool(use_state_fusion)
        self.backbone = TemporalUNetBackbone(
            in_ch=int(in_channels),
            base_dim=int(base_dim),
            dropout=float(dropout),
            temporal_modes=_as_mode_list(temporal_modes),
        )
        head_in = self.backbone.out_dim + (3 if self.use_state_fusion else 0)
        self.head = StageDeltaHead(head_in, self.stage_len, dropout=float(dropout))

    def forward(
        self,
        window: torch.Tensor,
        current_norm: torch.Tensor,
        last_observed_norm: torch.Tensor,
    ) -> torch.Tensor:
        feat = self.backbone(window)
        if self.use_state_fusion:
            state_delta_norm = current_norm - last_observed_norm
            feat = torch.cat([feat, current_norm, last_observed_norm, state_delta_norm], dim=1)
        return self.head(feat)


class LeadSpecialistSSTModel(nn.Module):
    """Pure-SST lead-range specialist baseline.

    The model splits the 7-day forecast into several specialist stages, for
    example `[day1-day2], [day3-day4], [day5-day7]`. After every stage, predicted
    SST anomaly fields are normalized and appended back into the 30-day input
    window before the next stage runs.
    """

    def __init__(self, cfg: Dict, channel_names: List[str]) -> None:
        super().__init__()
        data_cfg = cfg["data"]
        model_cfg = cfg.get("model", {})
        specialist_cfg = model_cfg.get("lead_specialist", {})

        self.channel_names = list(channel_names)
        if self.channel_names != ["sst"]:
            raise ValueError(f"LeadSpecialistSSTModel is a pure SST baseline; got channels={self.channel_names}.")
        self.input_len = int(data_cfg["input_len"])
        self.pred_len = int(data_cfg["pred_len"])
        self.prediction_mode = str(model_cfg.get("prediction_mode", "residual")).lower()
        if self.prediction_mode != "residual":
            raise ValueError("LeadSpecialistSSTModel expects prediction_mode=residual.")

        runtime = cfg.get("_runtime", {})
        means = runtime.get("channel_stats_mean")
        stds = runtime.get("channel_stats_std")
        if means is None or stds is None:
            raise ValueError(
                "Lead-specialist feedback needs runtime channel stats. "
                "Use scripts/train.py, scripts/test.py, or scripts/diagnose.py."
            )
        self.register_buffer("sst_mean", torch.tensor(float(means[0]), dtype=torch.float32), persistent=False)
        self.register_buffer("sst_std", torch.tensor(max(float(stds[0]), 1e-6), dtype=torch.float32), persistent=False)

        stage_lengths = [int(v) for v in specialist_cfg.get("stage_lengths", [2, 2, 3])]
        if sum(stage_lengths) != self.pred_len:
            raise ValueError(f"sum(model.lead_specialist.stage_lengths) must equal pred_len={self.pred_len}.")
        self.detach_stage_feedback = bool(specialist_cfg.get("detach_stage_feedback", False))
        self.use_state_fusion = bool(specialist_cfg.get("use_state_fusion", True))

        base_dims = _as_int_list(specialist_cfg.get("stage_base_dims", [24, 24, 32]), len(stage_lengths), "stage_base_dims")
        dropouts = [
            float(v)
            for v in (
                specialist_cfg.get("stage_dropouts")
                or [specialist_cfg.get("dropout", 0.1) for _ in stage_lengths]
            )
        ]
        while len(dropouts) < len(stage_lengths):
            dropouts.append(dropouts[-1])
        dropouts = dropouts[: len(stage_lengths)]
        temporal_modes = specialist_cfg.get("temporal_modes", ["mean_last", "convgru", "convgru"])

        self.stages = nn.ModuleList(
            [
                LeadSpecialistStage(
                    in_channels=len(self.channel_names),
                    stage_len=stage_len,
                    base_dim=base_dim,
                    dropout=dropout,
                    temporal_modes=temporal_modes,
                    use_state_fusion=self.use_state_fusion,
                )
                for stage_len, base_dim, dropout in zip(stage_lengths, base_dims, dropouts)
            ]
        )

    def _normalize_sst(self, sst: torch.Tensor) -> torch.Tensor:
        return (sst - self.sst_mean.to(dtype=sst.dtype)) / self.sst_std.to(dtype=sst.dtype)

    def _denormalize_sst(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sst_std.to(dtype=x.dtype) + self.sst_mean.to(dtype=x.dtype)

    def _last_sst_anchor(self, x: torch.Tensor, last_sst: torch.Tensor | None) -> torch.Tensor:
        if last_sst is None:
            return self._denormalize_sst(x[:, -1, :1])
        if last_sst.ndim == 3:
            last_sst = last_sst[:, None]
        if last_sst.ndim != 4:
            raise ValueError(f"Expected last_sst shape [B,1,H,W] or [B,H,W], got {list(last_sst.shape)}.")
        return last_sst

    def forward(
        self,
        x: torch.Tensor,
        last_sst: torch.Tensor | None = None,
        return_components: bool = False,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        batch, time, channels, _, _ = x.shape
        if time != self.input_len or channels != 1:
            raise ValueError(f"Expected input shape [B,{self.input_len},1,H,W], got {list(x.shape)}.")

        window = x
        current = self._last_sst_anchor(x, last_sst)
        last_observed = current
        preds = []
        deltas = []
        for stage in self.stages:
            current_norm = self._normalize_sst(current)
            last_observed_norm = self._normalize_sst(last_observed)
            stage_delta = stage(window, current_norm, last_observed_norm)
            stage_pred = current[:, None] + stage_delta[:, :, None]
            preds.append(stage_pred)
            deltas.append(stage_delta[:, :, None])

            feedback = self._normalize_sst(stage_pred)
            if self.detach_stage_feedback:
                feedback = feedback.detach()
            window = torch.cat([window[:, stage.stage_len :], feedback], dim=1)
            current = stage_pred[:, -1]

        pred = torch.cat(preds, dim=1)
        delta = torch.cat(deltas, dim=1)
        if pred.shape[1] != self.pred_len:
            raise RuntimeError(f"Lead specialist produced {pred.shape[1]} steps, expected {self.pred_len}.")
        if return_components:
            return {"pred": pred, "lead_specialist_delta": delta}
        return pred

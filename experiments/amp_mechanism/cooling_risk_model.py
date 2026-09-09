from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

from src.stv.unet_model import TemporalUNetBackbone


def _valid_groups(channels: int, requested: int) -> int:
    requested = max(int(requested), 1)
    for groups in range(min(requested, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class FutureProxyContextEncoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.net = nn.Sequential(
            nn.Conv2d(self.in_channels + 1, self.out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(self.out_channels, 8), self.out_channels),
            nn.GELU(),
            nn.Dropout2d(float(dropout)),
            nn.Conv2d(self.out_channels, self.out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(self.out_channels, 8), self.out_channels),
            nn.GELU(),
        )

    def forward(self, proxy: torch.Tensor) -> torch.Tensor:
        if proxy.ndim != 4:
            raise ValueError(f"Expected future proxy lead [B,C,H,W], got {list(proxy.shape)}.")
        strength = proxy.abs().mean(dim=1, keepdim=True)
        return self.net(torch.cat([proxy, strength], dim=1))


class CoolingRiskPredictor(nn.Module):
    """Predict cooling/warming event risk maps from history and optional future forcing proxy."""

    def __init__(
        self,
        in_channels: int,
        pred_len: int,
        out_channels: int = 2,
        base_dim: int = 24,
        head_hidden_dim: int = 48,
        dropout: float = 0.1,
        temporal_modes: Sequence[str] = ("mean_last", "convgru", "convgru"),
        use_coord_channels: bool = True,
        use_time_context: bool = True,
        future_proxy_channels: int = 0,
        future_proxy_hidden_dim: int = 16,
    ) -> None:
        super().__init__()
        self.pred_len = int(pred_len)
        self.out_channels = int(out_channels)
        self.use_coord_channels = bool(use_coord_channels)
        self.use_time_context = bool(use_time_context)
        self.future_proxy_channels = int(future_proxy_channels)

        self.backbone = TemporalUNetBackbone(
            in_ch=int(in_channels),
            base_dim=int(base_dim),
            dropout=float(dropout),
            temporal_modes=list(temporal_modes),
        )
        context_channels = 0
        if self.use_coord_channels:
            context_channels += 2
        if self.use_time_context:
            context_channels += 5

        self.future_proxy_encoder: Optional[FutureProxyContextEncoder] = None
        if self.future_proxy_channels > 0:
            self.future_proxy_encoder = FutureProxyContextEncoder(
                self.future_proxy_channels,
                int(future_proxy_hidden_dim),
                float(dropout),
            )
            context_channels += int(future_proxy_hidden_dim)

        hidden = max(int(head_hidden_dim), self.backbone.out_dim)
        self.head = nn.Sequential(
            nn.Conv2d(self.backbone.out_dim + context_channels, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(hidden, 8), hidden),
            nn.GELU(),
            nn.Dropout2d(float(dropout)),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(hidden, 8), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, self.out_channels, kernel_size=1),
        )

    @staticmethod
    def _coord_channels(batch: int, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        lat = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
        lon = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
        yy = lat[None, None, :, None].expand(batch, 1, height, width)
        xx = lon[None, None, None, :].expand(batch, 1, height, width)
        return torch.cat([yy, xx], dim=1)

    @staticmethod
    def _scalar_map(values: torch.Tensor, lead_idx: int, height: int, width: int) -> torch.Tensor:
        return values[:, lead_idx, None, None, None].expand(-1, 1, height, width)

    def _lead_context(
        self,
        batch_context: Optional[Dict[str, torch.Tensor]],
        lead_idx: int,
        batch: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> List[torch.Tensor]:
        parts: List[torch.Tensor] = []
        if self.use_coord_channels:
            parts.append(self._coord_channels(batch, height, width, device, dtype))
        if self.use_time_context:
            if batch_context is None:
                zeros = torch.zeros((batch, self.pred_len), device=device, dtype=dtype)
                lead_norm = torch.linspace(1.0 / self.pred_len, 1.0, self.pred_len, device=device, dtype=dtype)[None]
                context = {
                    "target_doy_sin": zeros,
                    "target_doy_cos": zeros,
                    "target_month_sin": zeros,
                    "target_month_cos": zeros,
                    "lead_norm": lead_norm.expand(batch, -1),
                }
            else:
                context = batch_context
            for key in ("target_doy_sin", "target_doy_cos", "target_month_sin", "target_month_cos", "lead_norm"):
                values = context.get(key)
                if values is None:
                    values = torch.zeros((batch, self.pred_len), device=device, dtype=dtype)
                parts.append(self._scalar_map(values.to(device=device, dtype=dtype), lead_idx, height, width))
        if self.future_proxy_encoder is not None:
            if batch_context is None or "future_proxy" not in batch_context:
                proxy = torch.zeros((batch, self.future_proxy_channels, height, width), device=device, dtype=dtype)
            else:
                proxy_seq = batch_context["future_proxy"].to(device=device, dtype=dtype)
                proxy = proxy_seq[:, lead_idx]
            parts.append(self.future_proxy_encoder(proxy))
        return parts

    def forward(
        self,
        x: torch.Tensor,
        batch_context: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected x [B,T,C,H,W], got {list(x.shape)}.")
        feat = self.backbone(x)
        batch, _, height, width = feat.shape
        logits = []
        for lead_idx in range(self.pred_len):
            parts = [feat] + self._lead_context(
                batch_context,
                lead_idx,
                batch,
                height,
                width,
                feat.device,
                feat.dtype,
            )
            logits.append(self.head(torch.cat(parts, dim=1)))
        return torch.stack(logits, dim=1)

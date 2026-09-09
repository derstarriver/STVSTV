from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import nn

from src.stv.unet_model import TemporalUNetBackbone


def _valid_groups(channels: int, requested: int) -> int:
    requested = max(int(requested), 1)
    for groups in range(min(requested, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _stage_lengths(values: Sequence[int] | None, pred_len: int) -> List[int]:
    if values is None:
        values = [2, 2, pred_len - 4]
    out = [int(v) for v in values]
    if sum(out) != int(pred_len):
        raise ValueError(f"stage_lengths must sum to pred_len={pred_len}, got {out}.")
    return out


def _parse_keep_leads(value: Any, pred_len: int) -> List[int]:
    if value is None:
        return list(range(1, pred_len + 1))
    if isinstance(value, str):
        leads = set()
        for raw_token in value.replace(" ", "").split(","):
            if not raw_token:
                continue
            if "-" in raw_token:
                start_s, end_s = raw_token.split("-", 1)
                start, end = int(start_s), int(end_s)
                if end < start:
                    raise ValueError(f"Invalid future_wind_oracle.keep_leads range: {raw_token!r}.")
                leads.update(range(start, end + 1))
            else:
                leads.add(int(raw_token))
    else:
        leads = {int(lead) for lead in value}
    bad = sorted(lead for lead in leads if lead < 1 or lead > pred_len)
    if bad:
        raise ValueError(f"future_wind_oracle.keep_leads contains out-of-range leads 1..{pred_len}: {bad}")
    return sorted(leads)


class LeadAmpHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, max_amp_scale: float, dropout: float, gate_bias: float) -> None:
        super().__init__()
        hidden_channels = max(int(hidden_channels), 16)
        self.max_amp_scale = float(max_amp_scale)
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(hidden_channels, 8), hidden_channels),
            nn.GELU(),
            nn.Dropout2d(float(dropout)),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(hidden_channels, 8), hidden_channels),
            nn.GELU(),
        )
        self.delta = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        self.scale_gate = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        nn.init.trunc_normal_(self.delta.weight, std=1e-3)
        nn.init.zeros_(self.delta.bias)
        nn.init.trunc_normal_(self.scale_gate.weight, std=1e-3)
        nn.init.constant_(self.scale_gate.bias, float(gate_bias))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.trunk(x)
        base_delta = self.delta(feat)
        scale_gate = torch.sigmoid(self.scale_gate(feat))
        amp_factor = 1.0 + self.max_amp_scale * scale_gate
        return base_delta * amp_factor, base_delta, scale_gate


class CoolingAwareProxyCorrection(nn.Module):
    """Gate a cooling-only proxy correction from predicted state and forcing context."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        dropout: float,
        max_cooling_delta: float,
        gate_bias: float,
        magnitude_bias: float,
    ) -> None:
        super().__init__()
        hidden_channels = max(int(hidden_channels), 16)
        self.max_cooling_delta = float(max_cooling_delta)
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(hidden_channels, 8), hidden_channels),
            nn.GELU(),
            nn.Dropout2d(float(dropout)),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(hidden_channels, 8), hidden_channels),
            nn.GELU(),
        )
        self.gate = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        self.magnitude = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        nn.init.trunc_normal_(self.gate.weight, std=1e-3)
        nn.init.constant_(self.gate.bias, float(gate_bias))
        nn.init.trunc_normal_(self.magnitude.weight, std=1e-3)
        nn.init.constant_(self.magnitude.bias, float(magnitude_bias))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.trunk(x)
        gate_logits = self.gate(feat)
        gate = torch.sigmoid(gate_logits)
        magnitude = self.max_cooling_delta * torch.sigmoid(self.magnitude(feat))
        correction = -(gate * magnitude)
        return correction, gate, magnitude, gate_logits


class FutureWindOracleEncoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels + 1, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(out_channels, 8), out_channels),
            nn.GELU(),
            nn.Dropout2d(float(dropout)),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(out_channels, 8), out_channels),
            nn.GELU(),
        )

    def forward(self, future_forcing_lead: torch.Tensor) -> torch.Tensor:
        if future_forcing_lead.ndim != 4:
            raise ValueError(f"Expected future forcing lead shape [B,C,H,W], got {list(future_forcing_lead.shape)}.")
        if future_forcing_lead.shape[1] >= 2:
            speed = torch.sqrt(future_forcing_lead[:, :1].square() + future_forcing_lead[:, 1:2].square() + 1e-6)
        else:
            speed = future_forcing_lead.abs().mean(dim=1, keepdim=True)
        return self.net(torch.cat([future_forcing_lead, speed], dim=1))


class HistoryWindEncoder(nn.Module):
    """Encode historical wind proxies without using future forcing."""

    def __init__(self, base_dim: int, dropout: float, temporal_modes: Sequence[str] | None = None) -> None:
        super().__init__()
        self.backbone = TemporalUNetBackbone(
            in_ch=5,
            base_dim=int(base_dim),
            dropout=float(dropout),
            temporal_modes=list(temporal_modes or ["mean_last", "convgru", "convgru"]),
        )
        self.out_dim = self.backbone.out_dim

    def forward(self, wind_proxy: torch.Tensor) -> torch.Tensor:
        if wind_proxy.ndim != 5:
            raise ValueError(f"Expected historical wind proxy [B,T,C,H,W], got {list(wind_proxy.shape)}.")
        return self.backbone(wind_proxy)


class AmpLeadHeadSSTModel(nn.Module):
    """Shared SST encoder + lead-range heads with optional wind context."""

    uses_batch_context = True

    def __init__(self, cfg: Dict, channel_names: List[str]) -> None:
        super().__init__()
        data_cfg = cfg["data"]
        model_cfg = cfg.get("model", {})
        amp_cfg = model_cfg.get("amp_lead_head", {})

        self.channel_names = list(channel_names)
        self.channel_to_idx = {name: idx for idx, name in enumerate(self.channel_names)}
        if "sst" not in self.channel_to_idx:
            raise ValueError(f"AmpLeadHeadSSTModel requires an sst input channel; got channels={self.channel_names}.")
        self.sst_idx = self.channel_to_idx["sst"]
        self.input_len = int(data_cfg["input_len"])
        self.pred_len = int(data_cfg["pred_len"])
        self.prediction_mode = str(model_cfg.get("prediction_mode", "residual")).lower()
        if self.prediction_mode != "residual":
            raise ValueError("AmpLeadHeadSSTModel expects prediction_mode=residual.")

        runtime = cfg.get("_runtime", {})
        means = runtime.get("channel_stats_mean")
        stds = runtime.get("channel_stats_std")
        if means is None or stds is None:
            raise ValueError("AmpLeadHeadSSTModel requires runtime channel stats.")
        self.register_buffer("sst_mean", torch.tensor(float(means[self.sst_idx]), dtype=torch.float32), persistent=False)
        self.register_buffer("sst_std", torch.tensor(max(float(stds[self.sst_idx]), 1e-6), dtype=torch.float32), persistent=False)
        self.u10_idx = self.channel_to_idx.get("u10")
        self.v10_idx = self.channel_to_idx.get("v10")
        if self.u10_idx is not None:
            self.register_buffer("u10_mean", torch.tensor(float(means[self.u10_idx]), dtype=torch.float32), persistent=False)
            self.register_buffer("u10_std", torch.tensor(max(float(stds[self.u10_idx]), 1e-6), dtype=torch.float32), persistent=False)
        if self.v10_idx is not None:
            self.register_buffer("v10_mean", torch.tensor(float(means[self.v10_idx]), dtype=torch.float32), persistent=False)
            self.register_buffer("v10_std", torch.tensor(max(float(stds[self.v10_idx]), 1e-6), dtype=torch.float32), persistent=False)

        base_dim = int(amp_cfg.get("base_dim", 28))
        dropout = float(amp_cfg.get("dropout", 0.1))
        temporal_modes = list(amp_cfg.get("temporal_modes", ["mean_last", "convgru", "convgru"]))
        self.stage_lengths = _stage_lengths(amp_cfg.get("stage_lengths", [2, 2, 3]), self.pred_len)
        self.use_coord = bool(amp_cfg.get("use_coord_channels", True))
        self.use_time_context = bool(amp_cfg.get("use_time_context", True))
        self.use_state_context = bool(amp_cfg.get("use_state_context", True))
        self.max_amp_scale = float(amp_cfg.get("max_amp_scale", 1.0))

        self.backbone = TemporalUNetBackbone(
            in_ch=1,
            base_dim=base_dim,
            dropout=dropout,
            temporal_modes=temporal_modes,
        )
        context_channels = 0
        if self.use_coord:
            context_channels += 2
        if self.use_time_context:
            context_channels += 5
        if self.use_state_context:
            context_channels += 3

        history_wind_cfg = amp_cfg.get("history_wind", {})
        if isinstance(history_wind_cfg, bool):
            history_wind_cfg = {"enabled": history_wind_cfg}
        self.use_history_wind = bool(history_wind_cfg.get("enabled", False))
        self.history_wind_encoder: Optional[HistoryWindEncoder] = None
        if self.use_history_wind:
            if self.u10_idx is None or self.v10_idx is None:
                raise ValueError("amp_lead_head.history_wind.enabled=true requires input_channels to include u10 and v10.")
            history_dim = int(history_wind_cfg.get("base_dim", history_wind_cfg.get("hidden_dim", 16)))
            history_modes = list(history_wind_cfg.get("temporal_modes", temporal_modes))
            self.history_wind_encoder = HistoryWindEncoder(history_dim, dropout, history_modes)
            context_channels += self.history_wind_encoder.out_dim

        oracle_cfg = amp_cfg.get("future_wind_oracle", {})
        if isinstance(oracle_cfg, bool):
            oracle_cfg = {"enabled": oracle_cfg}
        self.use_future_wind_oracle = bool(oracle_cfg.get("enabled", False))
        oracle_dim = int(oracle_cfg.get("hidden_dim", 16))
        future_channels = int(oracle_cfg.get("in_channels", len(data_cfg.get("return_future_forcing_channels", [])) or 2))
        self.future_wind_encoder: Optional[FutureWindOracleEncoder] = None
        self.future_wind_keep_leads = _parse_keep_leads(oracle_cfg.get("keep_leads"), self.pred_len)
        self.future_wind_to_base_head = bool(oracle_cfg.get("inject_to_base_head", True))
        future_context_channels = 0
        if self.use_future_wind_oracle:
            self.future_wind_encoder = FutureWindOracleEncoder(future_channels, oracle_dim, dropout)
            future_context_channels = oracle_dim

        head_context_channels = context_channels + (future_context_channels if self.future_wind_to_base_head else 0)
        head_in = self.backbone.out_dim + head_context_channels
        hidden = int(amp_cfg.get("head_hidden_dim", max(self.backbone.out_dim, 32)))
        gate_bias = float(amp_cfg.get("gate_init_bias", -2.0))
        self.heads = nn.ModuleList(
            LeadAmpHead(
                head_in,
                hidden_channels=hidden,
                max_amp_scale=self.max_amp_scale,
                dropout=dropout,
                gate_bias=gate_bias,
            )
            for _ in self.stage_lengths
        )

        cooling_cfg = amp_cfg.get("cooling_proxy_correction", {})
        if isinstance(cooling_cfg, bool):
            cooling_cfg = {"enabled": cooling_cfg}
        self.use_cooling_proxy_correction = bool(cooling_cfg.get("enabled", False))
        if self.use_cooling_proxy_correction and not self.use_future_wind_oracle:
            raise ValueError(
                "amp_lead_head.cooling_proxy_correction.enabled=true requires "
                "amp_lead_head.future_wind_oracle.enabled=true."
            )
        self.cooling_proxy_head: Optional[CoolingAwareProxyCorrection] = None
        if self.use_cooling_proxy_correction:
            cooling_in = self.backbone.out_dim + context_channels + future_context_channels + 2
            cooling_hidden = int(cooling_cfg.get("hidden_dim", hidden))
            self.cooling_proxy_head = CoolingAwareProxyCorrection(
                cooling_in,
                hidden_channels=cooling_hidden,
                dropout=float(cooling_cfg.get("dropout", dropout)),
                max_cooling_delta=float(cooling_cfg.get("max_cooling_delta", 1.5)),
                gate_bias=float(cooling_cfg.get("gate_init_bias", -2.0)),
                magnitude_bias=float(cooling_cfg.get("magnitude_init_bias", -3.0)),
            )

    def _normalize_sst(self, sst: torch.Tensor) -> torch.Tensor:
        return (sst - self.sst_mean.to(dtype=sst.dtype)) / self.sst_std.to(dtype=sst.dtype)

    def _denormalize_sst(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sst_std.to(dtype=x.dtype) + self.sst_mean.to(dtype=x.dtype)

    @staticmethod
    def _coord_channels(batch: int, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        lat = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
        lon = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
        yy = lat[None, None, :, None].expand(batch, 1, height, width)
        xx = lon[None, None, None, :].expand(batch, 1, height, width)
        return torch.cat([yy, xx], dim=1)

    def _context_scalar_map(
        self,
        values: torch.Tensor,
        lead_idx: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        return values[:, lead_idx, None, None, None].expand(-1, 1, height, width)

    def _lead_context(
        self,
        batch_context: Optional[Dict[str, torch.Tensor]],
        lead_idx: int,
        current: torch.Tensor,
        last_observed: torch.Tensor,
        future_forcing: Optional[torch.Tensor],
        history_wind_feat: Optional[torch.Tensor],
        include_future_wind: bool = True,
    ) -> List[torch.Tensor]:
        batch, _, height, width = current.shape
        dtype = current.dtype
        device = current.device
        parts: List[torch.Tensor] = []
        if self.use_coord:
            parts.append(self._coord_channels(batch, height, width, device, dtype))
        if self.use_time_context:
            if batch_context is None:
                zeros = current.new_zeros((batch, self.pred_len))
                lead_norm = torch.linspace(1.0 / self.pred_len, 1.0, self.pred_len, device=device, dtype=dtype)[None].expand(batch, -1)
                context = {
                    "target_doy_sin": zeros,
                    "target_doy_cos": zeros,
                    "target_month_sin": zeros,
                    "target_month_cos": zeros,
                    "lead_norm": lead_norm,
                }
            else:
                context = batch_context
            for key in ("target_doy_sin", "target_doy_cos", "target_month_sin", "target_month_cos", "lead_norm"):
                values = context.get(key)
                if values is None:
                    values = current.new_zeros((batch, self.pred_len))
                parts.append(self._context_scalar_map(values.to(dtype=dtype), lead_idx, height, width))
        if self.use_state_context:
            current_norm = self._normalize_sst(current)
            last_norm = self._normalize_sst(last_observed)
            parts.extend([current_norm, last_norm, current_norm - last_norm])
        if self.use_history_wind:
            if history_wind_feat is None:
                raise RuntimeError("history_wind is enabled but no historical wind feature was computed.")
            parts.append(history_wind_feat)
        if self.use_future_wind_oracle and include_future_wind:
            if future_forcing is None:
                raise ValueError("future_wind_oracle.enabled=true requires batch['future_forcing'].")
            if self.future_wind_encoder is None:
                raise RuntimeError("future_wind_oracle is enabled but encoder is missing.")
            forcing_lead = future_forcing[:, lead_idx].to(dtype=dtype)
            if lead_idx + 1 not in self.future_wind_keep_leads:
                forcing_lead = torch.zeros_like(forcing_lead)
            parts.append(self.future_wind_encoder(forcing_lead))
        return parts

    def _history_wind_proxy(self, x: torch.Tensor) -> torch.Tensor:
        if self.u10_idx is None or self.v10_idx is None:
            raise RuntimeError("Historical wind proxy requires u10/v10 channels.")
        u = x[:, :, self.u10_idx : self.u10_idx + 1] * self.u10_std.to(dtype=x.dtype) + self.u10_mean.to(dtype=x.dtype)
        v = x[:, :, self.v10_idx : self.v10_idx + 1] * self.v10_std.to(dtype=x.dtype) + self.v10_mean.to(dtype=x.dtype)
        speed = torch.sqrt(u.square() + v.square() + 1e-6)
        prev_u = torch.cat([u[:, :1], u[:, :-1]], dim=1)
        prev_v = torch.cat([v[:, :1], v[:, :-1]], dim=1)
        du = u - prev_u
        dv = v - prev_v
        return torch.cat([u, v, speed, du, dv], dim=2)

    def _stage_index(self, lead_idx: int) -> int:
        total = 0
        for idx, length in enumerate(self.stage_lengths):
            total += length
            if lead_idx < total:
                return idx
        return len(self.stage_lengths) - 1

    def _last_sst_anchor(self, x: torch.Tensor, last_sst: Optional[torch.Tensor]) -> torch.Tensor:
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
        last_sst: Optional[torch.Tensor] = None,
        return_components: bool = False,
        batch_context: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        batch, time, channels, _, _ = x.shape
        if time != self.input_len or channels != len(self.channel_names):
            raise ValueError(f"Expected input shape [B,{self.input_len},{len(self.channel_names)},H,W], got {list(x.shape)}.")

        sst_window = x[:, :, self.sst_idx : self.sst_idx + 1]
        shared_feat = self.backbone(sst_window)
        history_wind_feat = None
        if self.use_history_wind:
            if self.history_wind_encoder is None:
                raise RuntimeError("history_wind is enabled but encoder is missing.")
            history_wind_feat = self.history_wind_encoder(self._history_wind_proxy(x))
        current = self._last_sst_anchor(sst_window, last_sst)
        last_observed = current
        future_forcing = None if batch_context is None else batch_context.get("future_forcing")
        preds = []
        corrected_deltas = []
        base_deltas = []
        scale_gates = []
        pre_cooling_deltas = []
        cooling_corrections = []
        cooling_gates = []
        cooling_magnitudes = []
        cooling_gate_logit_list = []
        for lead_idx in range(self.pred_len):
            parts = [shared_feat] + self._lead_context(
                batch_context,
                lead_idx,
                current,
                last_observed,
                future_forcing,
                history_wind_feat,
                include_future_wind=self.future_wind_to_base_head,
            )
            head = self.heads[self._stage_index(lead_idx)]
            head_input = torch.cat(parts, dim=1)
            corrected_delta, base_delta, scale_gate = head(head_input)
            pre_cooling_delta = corrected_delta
            if self.use_cooling_proxy_correction:
                if self.cooling_proxy_head is None:
                    raise RuntimeError("cooling_proxy_correction is enabled but correction head is missing.")
                cooling_parts = [shared_feat] + self._lead_context(
                    batch_context,
                    lead_idx,
                    current,
                    last_observed,
                    future_forcing,
                    history_wind_feat,
                    include_future_wind=True,
                )
                cooling_input = torch.cat(cooling_parts + [pre_cooling_delta, pre_cooling_delta.abs()], dim=1)
                cooling_correction, cooling_gate, cooling_magnitude, cooling_gate_logit = self.cooling_proxy_head(cooling_input)
                if batch_context is not None and "cooling_risk" in batch_context:
                    risk = batch_context["cooling_risk"][:, lead_idx].to(device=cooling_gate.device, dtype=cooling_gate.dtype)
                    if risk.ndim == 3:
                        risk = risk[:, None]
                    risk = risk.clamp(0.0, 1.0)
                    cooling_gate = cooling_gate * risk
                    cooling_correction = -(cooling_gate * cooling_magnitude)
                corrected_delta = corrected_delta + cooling_correction
            else:
                cooling_correction = torch.zeros_like(corrected_delta)
                cooling_gate = torch.zeros_like(corrected_delta)
                cooling_magnitude = torch.zeros_like(corrected_delta)
                cooling_gate_logit = torch.zeros_like(corrected_delta)
            current = current + corrected_delta
            preds.append(current)
            corrected_deltas.append(corrected_delta)
            base_deltas.append(base_delta)
            scale_gates.append(scale_gate)
            pre_cooling_deltas.append(pre_cooling_delta)
            cooling_corrections.append(cooling_correction)
            cooling_gates.append(cooling_gate)
            cooling_magnitudes.append(cooling_magnitude)
            cooling_gate_logit_list.append(cooling_gate_logit)
        pred = torch.stack(preds, dim=1)
        corrected_delta_seq = torch.stack(corrected_deltas, dim=1)
        base_delta_seq = torch.stack(base_deltas, dim=1)
        scale_gate_seq = torch.stack(scale_gates, dim=1)
        pre_cooling_delta_seq = torch.stack(pre_cooling_deltas, dim=1)
        cooling_correction_seq = torch.stack(cooling_corrections, dim=1)
        cooling_gate_seq = torch.stack(cooling_gates, dim=1)
        cooling_magnitude_seq = torch.stack(cooling_magnitudes, dim=1)
        cooling_gate_logit_seq = torch.stack(cooling_gate_logit_list, dim=1)
        if return_components:
            return {
                "pred": pred,
                "amp_corrected_delta": corrected_delta_seq,
                "amp_base_delta": base_delta_seq,
                "amp_scale_gate": scale_gate_seq,
                "amp_pre_cooling_delta": pre_cooling_delta_seq,
                "cooling_proxy_correction": cooling_correction_seq,
                "cooling_proxy_gate": cooling_gate_seq,
                "cooling_proxy_gate_logit": cooling_gate_logit_seq,
                "cooling_proxy_magnitude": cooling_magnitude_seq,
            }
        return pred

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F


def _grad_x(x: torch.Tensor) -> torch.Tensor:
    return F.pad((x[..., :, 2:] - x[..., :, :-2]) * 0.5, (1, 1, 0, 0), mode="replicate")


def _grad_y(x: torch.Tensor) -> torch.Tensor:
    return F.pad((x[..., 2:, :] - x[..., :-2, :]) * 0.5, (0, 0, 1, 1), mode="replicate")


def _norm_groups(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(_norm_groups(out_ch), out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(_norm_groups(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(_norm_groups(out_ch), out_ch),
            nn.GELU(),
            ConvBlock(out_ch, out_ch, dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float) -> None:
        super().__init__()
        self.fuse = ConvBlock(in_ch + skip_ch, out_ch, dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, skip], dim=1))


class FeatureModulator(nn.Module):
    def __init__(self, feature_ch: int, cond_ch: int, dropout: float, init_scale: float) -> None:
        super().__init__()
        hidden_ch = max(feature_ch, cond_ch)
        self.net = nn.Sequential(
            nn.Conv2d(cond_ch, hidden_ch, kernel_size=3, padding=1),
            nn.GroupNorm(_norm_groups(hidden_ch), hidden_ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden_ch, feature_ch * 2, kernel_size=1),
        )
        self.alpha = nn.Parameter(torch.tensor(float(init_scale)))
        final = self.net[-1]
        if isinstance(final, nn.Conv2d):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def forward(self, feature: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        if condition.shape[-2:] != feature.shape[-2:]:
            condition = F.interpolate(condition, size=feature.shape[-2:], mode="bilinear", align_corners=False)
        gamma, beta = self.net(condition).chunk(2, dim=1)
        alpha = self.alpha.to(dtype=feature.dtype)
        return feature * (1.0 + alpha * torch.tanh(gamma)) + alpha * beta


class ConvGRUCell(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.gates = nn.Conv2d(channels * 2, channels * 2, kernel_size=kernel_size, padding=padding)
        self.candidate = nn.Conv2d(channels * 2, channels, kernel_size=kernel_size, padding=padding)

    def forward(self, x: torch.Tensor, h: Optional[torch.Tensor]) -> torch.Tensor:
        if h is None:
            h = torch.zeros_like(x)
        gate_input = torch.cat([x, h], dim=1)
        update, reset = self.gates(gate_input).chunk(2, dim=1)
        update = torch.sigmoid(update)
        reset = torch.sigmoid(reset)
        cand = torch.tanh(self.candidate(torch.cat([x, reset * h], dim=1)))
        return (1.0 - update) * h + update * cand


class TemporalReducer(nn.Module):
    def __init__(self, channels: int, mode: str, dropout: float) -> None:
        super().__init__()
        self.mode = mode
        if mode == "convgru":
            self.gru = ConvGRUCell(channels)
            self.refine = ConvBlock(channels, channels, dropout)
        elif mode == "mean_last":
            self.refine = nn.Sequential(
                nn.Conv2d(channels * 2, channels, kernel_size=1),
                nn.GroupNorm(_norm_groups(channels), channels),
                nn.GELU(),
                ConvBlock(channels, channels, dropout),
            )
        elif mode == "last":
            self.refine = ConvBlock(channels, channels, dropout)
        else:
            raise ValueError(f"Unsupported temporal reducer mode: {mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B, T, C, H, W
        if self.mode == "convgru":
            h = None
            for step in range(x.shape[1]):
                h = self.gru(x[:, step], h)
            return self.refine(h)
        if self.mode == "mean_last":
            return self.refine(torch.cat([x[:, -1], x.mean(dim=1)], dim=1))
        return self.refine(x[:, -1])


class TemporalUNetBackbone(nn.Module):
    def __init__(
        self,
        in_ch: int,
        base_dim: int,
        dropout: float,
        temporal_modes: Sequence[str],
        modulation_channels: Optional[Sequence[int]] = None,
        modulation_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if len(temporal_modes) != 3:
            raise ValueError("TemporalUNetBackbone currently expects exactly 3 temporal modes.")
        dims = [base_dim, base_dim * 2, base_dim * 4]
        self.stem = ConvBlock(in_ch, dims[0], dropout)
        self.down1 = DownBlock(dims[0], dims[1], dropout)
        self.down2 = DownBlock(dims[1], dims[2], dropout)
        self.reduce0 = TemporalReducer(dims[0], temporal_modes[0], dropout)
        self.reduce1 = TemporalReducer(dims[1], temporal_modes[1], dropout)
        self.reduce2 = TemporalReducer(dims[2], temporal_modes[2], dropout)
        self.bottleneck = ConvBlock(dims[2], dims[2], dropout)
        self.up1 = UpBlock(dims[2], dims[1], dims[1], dropout)
        self.up0 = UpBlock(dims[1], dims[0], dims[0], dropout)
        self.out_dim = dims[0]
        self.out_dims = dims

        self.use_modulation = modulation_channels is not None
        if self.use_modulation:
            if len(modulation_channels) != 3:
                raise ValueError("TemporalUNetBackbone modulation_channels must contain 3 scales.")
            self.mod_enc0 = FeatureModulator(dims[0], modulation_channels[0], dropout, modulation_init_scale)
            self.mod_enc1 = FeatureModulator(dims[1], modulation_channels[1], dropout, modulation_init_scale)
            self.mod_bottleneck = FeatureModulator(dims[2], modulation_channels[2], dropout, modulation_init_scale)
            self.mod_dec1 = FeatureModulator(dims[1], modulation_channels[1], dropout, modulation_init_scale)
            self.mod_dec0 = FeatureModulator(dims[0], modulation_channels[0], dropout, modulation_init_scale)

    def _encode_sequence(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, c, h, w = x.shape
        y = x.reshape(b * t, c, h, w)
        e0 = self.stem(y)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        e0 = e0.reshape(b, t, e0.shape[1], e0.shape[2], e0.shape[3])
        e1 = e1.reshape(b, t, e1.shape[1], e1.shape[2], e1.shape[3])
        e2 = e2.reshape(b, t, e2.shape[1], e2.shape[2], e2.shape[3])
        return e0, e1, e2

    def forward(self, x: torch.Tensor, modulation_features: Optional[Sequence[torch.Tensor]] = None) -> torch.Tensor:
        if modulation_features is not None and not self.use_modulation:
            raise ValueError("modulation_features were provided, but this TemporalUNetBackbone has no modulators.")
        if self.use_modulation and modulation_features is None:
            raise ValueError("This TemporalUNetBackbone requires modulation_features.")

        e0, e1, e2 = self._encode_sequence(x)
        s0 = self.reduce0(e0)
        s1 = self.reduce1(e1)
        s2 = self.bottleneck(self.reduce2(e2))

        if modulation_features is not None:
            m0, m1, m2 = modulation_features
            s0 = self.mod_enc0(s0, m0)
            s1 = self.mod_enc1(s1, m1)
            s2 = self.mod_bottleneck(s2, m2)

        y = self.up1(s2, s1)
        if modulation_features is not None:
            y = self.mod_dec1(y, modulation_features[1])
        y = self.up0(y, s0)
        if modulation_features is not None:
            y = self.mod_dec0(y, modulation_features[0])
        return y


class TemporalPyramidEncoder(nn.Module):
    def __init__(
        self,
        in_ch: int,
        base_dim: int,
        dropout: float,
        temporal_modes: Sequence[str],
    ) -> None:
        super().__init__()
        if len(temporal_modes) != 3:
            raise ValueError("TemporalPyramidEncoder currently expects exactly 3 temporal modes.")
        dims = [base_dim, base_dim * 2, base_dim * 4]
        self.stem = ConvBlock(in_ch, dims[0], dropout)
        self.down1 = DownBlock(dims[0], dims[1], dropout)
        self.down2 = DownBlock(dims[1], dims[2], dropout)
        self.reduce0 = TemporalReducer(dims[0], temporal_modes[0], dropout)
        self.reduce1 = TemporalReducer(dims[1], temporal_modes[1], dropout)
        self.reduce2 = TemporalReducer(dims[2], temporal_modes[2], dropout)
        self.bottleneck = ConvBlock(dims[2], dims[2], dropout)
        self.out_dims = dims

    def _encode_sequence(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, c, h, w = x.shape
        y = x.reshape(b * t, c, h, w)
        e0 = self.stem(y)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        e0 = e0.reshape(b, t, e0.shape[1], e0.shape[2], e0.shape[3])
        e1 = e1.reshape(b, t, e1.shape[1], e1.shape[2], e1.shape[3])
        e2 = e2.reshape(b, t, e2.shape[1], e2.shape[2], e2.shape[3])
        return e0, e1, e2

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e0, e1, e2 = self._encode_sequence(x)
        return self.reduce0(e0), self.reduce1(e1), self.bottleneck(self.reduce2(e2))


class WindEventEncoder(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(in_ch * 4, out_ch, dropout),
            ConvBlock(out_ch, out_ch, dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B, T, C, H, W. Summaries keep this branch light enough to sit on top of SLA-Film.
        last = x[:, -1]
        mean = x.mean(dim=1)
        trend = x[:, -1] - x[:, 0]
        max_abs = x.abs().amax(dim=1)
        return self.net(torch.cat([last, mean, trend, max_abs], dim=1))


class STVUNetDynamicsModel(nn.Module):
    """Multi-scale temporal U-Net with signed ODAM-compatible outputs."""

    def __init__(self, cfg: Dict, channel_names: List[str]) -> None:
        super().__init__()
        mcfg = cfg["model"]
        unet_cfg = mcfg.get("unet", {})
        self.pred_len = int(cfg["data"]["pred_len"])
        self.channel_names = channel_names
        self.channel_to_idx = {name: i for i, name in enumerate(channel_names)}
        self.prediction_mode = str(mcfg.get("prediction_mode", "signed_gated_residual"))
        if self.prediction_mode not in {"residual", "gated_residual", "signed_gated_residual"}:
            raise ValueError("STVUNetDynamicsModel supports residual, gated_residual, and signed_gated_residual.")
        if self.prediction_mode in {"gated_residual", "signed_gated_residual"} and not bool(mcfg.get("use_dynamics", True)):
            raise ValueError(f"prediction_mode={self.prediction_mode} requires model.use_dynamics=true")
        if self.prediction_mode in {"gated_residual", "signed_gated_residual"}:
            missing_dynamic_channels = [
                name for name in ("sst", "u10", "v10", "sla") if name not in self.channel_to_idx
            ]
            if missing_dynamic_channels:
                raise KeyError(
                    f"prediction_mode={self.prediction_mode} requires dynamic input channels "
                    f"{missing_dynamic_channels}. Set prediction_mode=residual for SST-only runs."
                )

        base_dim = int(unet_cfg.get("base_dim", 24))
        dropout = float(unet_cfg.get("dropout", mcfg.get("dropout", 0.1)))
        temporal_modes = list(unet_cfg.get("temporal_modes", ["mean_last", "convgru", "convgru"]))
        self.state_channels = list(unet_cfg.get("state_channels", ["sst"]))
        if "sst" not in self.state_channels:
            raise ValueError("model.unet.state_channels must include 'sst' so residual prediction has an SST state anchor.")
        missing_state_channels = [name for name in self.state_channels if name not in self.channel_to_idx]
        if missing_state_channels:
            raise KeyError(f"model.unet.state_channels contains missing input channels: {missing_state_channels}")
        self.dyn_delta_scale = float(mcfg.get("signed_gated_residual", {}).get("dyn_delta_scale", 0.5))
        if self.prediction_mode == "gated_residual":
            self.dyn_delta_scale = float(mcfg.get("gated_residual", {}).get("dyn_delta_scale", self.dyn_delta_scale))

        sla_mod_cfg = unet_cfg.get("sla_modulation", {})
        if isinstance(sla_mod_cfg, bool):
            sla_mod_cfg = {"enabled": sla_mod_cfg}
        self.use_sla_modulation = bool(sla_mod_cfg.get("enabled", False))
        modulation_channels = None
        modulation_init_scale = float(sla_mod_cfg.get("init_scale", 0.1))
        self.sla_modulation_channel = str(sla_mod_cfg.get("channel", "sla"))
        self.sla_encoder: Optional[TemporalPyramidEncoder] = None
        if self.use_sla_modulation:
            if self.sla_modulation_channel not in self.channel_to_idx:
                raise KeyError(f"model.unet.sla_modulation.channel={self.sla_modulation_channel!r} is not an input channel.")
            sla_base_dim = int(sla_mod_cfg.get("base_dim", base_dim))
            sla_dropout = float(sla_mod_cfg.get("dropout", dropout))
            sla_temporal_modes = list(sla_mod_cfg.get("temporal_modes", temporal_modes))
            self.sla_encoder = TemporalPyramidEncoder(1, sla_base_dim, sla_dropout, sla_temporal_modes)
            modulation_channels = self.sla_encoder.out_dims

        self.sst_backbone = TemporalUNetBackbone(
            len(self.state_channels),
            base_dim,
            dropout,
            temporal_modes,
            modulation_channels=modulation_channels,
            modulation_init_scale=modulation_init_scale,
        )
        self.dyn_backbone = TemporalUNetBackbone(10, base_dim, dropout, temporal_modes)
        feat_dim = self.sst_backbone.out_dim

        wind_event_cfg = mcfg.get("wind_event", {})
        if isinstance(wind_event_cfg, bool):
            wind_event_cfg = {"enabled": wind_event_cfg}
        self.use_wind_event = bool(wind_event_cfg.get("enabled", False))
        self.wind_event_delta_scale = float(wind_event_cfg.get("delta_scale", 0.5))
        if self.use_wind_event:
            missing_wind_channels = [name for name in ("sst", "u10", "v10") if name not in self.channel_to_idx]
            if missing_wind_channels:
                raise KeyError(
                    f"model.wind_event.enabled=true requires input channels {missing_wind_channels}."
                )
            event_dim = int(wind_event_cfg.get("hidden_dim", base_dim))
            event_dropout = float(wind_event_cfg.get("dropout", dropout))
            self.wind_event_encoder = WindEventEncoder(8, event_dim, event_dropout)
            self.wind_event_delta_head = self._make_head(event_dim, self.pred_len)
            self.wind_event_gate_head = self._make_head(feat_dim + event_dim, self.pred_len)
            event_gate_bias = float(wind_event_cfg.get("gate_init_bias", -2.5))
            self._init_head_bias(self.wind_event_gate_head, event_gate_bias)
        else:
            self.wind_event_encoder = None

        self.base_delta_head = self._make_head(feat_dim, self.pred_len)
        if self.prediction_mode == "gated_residual":
            self.dyn_delta_head = self._make_head(feat_dim, self.pred_len)
            self.gate_head = self._make_head(feat_dim * 2, self.pred_len)
            gate_bias = float(mcfg.get("gated_residual", {}).get("gate_init_bias", -2.0))
            self._init_head_bias(self.gate_head, gate_bias)
        elif self.prediction_mode == "signed_gated_residual":
            self.warm_amp_head = self._make_head(feat_dim, self.pred_len)
            self.cool_amp_head = self._make_head(feat_dim, self.pred_len)
            self.warm_gate_head = self._make_head(feat_dim * 2, self.pred_len)
            self.cool_gate_head = self._make_head(feat_dim * 2, self.pred_len)
            gate_bias = float(mcfg.get("signed_gated_residual", {}).get("gate_init_bias", -2.0))
            self._init_head_bias(self.warm_gate_head, gate_bias)
            self._init_head_bias(self.cool_gate_head, gate_bias)

    @staticmethod
    def _make_head(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(in_ch, out_ch, kernel_size=1),
        )

    @staticmethod
    def _init_head_bias(head: nn.Module, value: float) -> None:
        final = head[-1]
        if isinstance(final, nn.Conv2d):
            nn.init.constant_(final.bias, value)

    def _dynamic_proxy(self, x: torch.Tensor) -> torch.Tensor:
        sst = x[:, :, self.channel_to_idx["sst"]]
        u10 = x[:, :, self.channel_to_idx["u10"]]
        v10 = x[:, :, self.channel_to_idx["v10"]]
        sla = x[:, :, self.channel_to_idx["sla"]]

        wind_speed = torch.sqrt(u10.square() + v10.square() + 1e-6)
        du_dx, du_dy = _grad_x(u10), _grad_y(u10)
        dv_dx, dv_dy = _grad_x(v10), _grad_y(v10)
        curl = dv_dx - du_dy
        div = du_dx + dv_dy
        dsla_dx, dsla_dy = _grad_x(sla), _grad_y(sla)
        sla_grad = torch.sqrt(dsla_dx.square() + dsla_dy.square() + 1e-6)
        u_geo = -dsla_dy
        v_geo = dsla_dx
        adv_proxy = -(u_geo * _grad_x(sst) + v_geo * _grad_y(sst))

        return torch.stack(
            [u10, v10, sla, wind_speed, curl, div, sla_grad, u_geo, v_geo, adv_proxy],
            dim=2,
        )

    def _wind_event_proxy(self, x: torch.Tensor) -> torch.Tensor:
        sst = x[:, :, self.channel_to_idx["sst"]]
        u10 = x[:, :, self.channel_to_idx["u10"]]
        v10 = x[:, :, self.channel_to_idx["v10"]]

        wind_speed = torch.sqrt(u10.square() + v10.square() + 1e-6)
        prev_wind_speed = torch.cat([wind_speed[:, :1], wind_speed[:, :-1]], dim=1)
        wind_speed_tendency = wind_speed - prev_wind_speed
        du_dx, du_dy = _grad_x(u10), _grad_y(u10)
        dv_dx, dv_dy = _grad_x(v10), _grad_y(v10)
        curl = dv_dx - du_dy
        div = du_dx + dv_dy
        dsst_dx, dsst_dy = _grad_x(sst), _grad_y(sst)
        sst_grad = torch.sqrt(dsst_dx.square() + dsst_dy.square() + 1e-6)
        wind_sst_adv = -(u10 * dsst_dx + v10 * dsst_dy)

        return torch.stack(
            [u10, v10, wind_speed, wind_speed_tendency, curl, div, sst_grad, wind_sst_adv],
            dim=2,
        )

    def _state_input(self, x: torch.Tensor) -> torch.Tensor:
        parts = []
        for name in self.state_channels:
            idx = self.channel_to_idx[name]
            parts.append(x[:, :, idx : idx + 1])
        return torch.cat(parts, dim=2)

    def _sla_modulation_features(self, x: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if not self.use_sla_modulation:
            return None
        if self.sla_encoder is None:
            raise RuntimeError("SLA modulation is enabled but sla_encoder was not created.")
        idx = self.channel_to_idx[self.sla_modulation_channel]
        return self.sla_encoder(x[:, :, idx : idx + 1])

    def _wind_event_correction(self, x: torch.Tensor, sst_feat: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if not self.use_wind_event:
            return None
        if self.wind_event_encoder is None:
            raise RuntimeError("wind_event is enabled but wind_event_encoder was not created.")
        event_feat = self.wind_event_encoder(self._wind_event_proxy(x))
        event_delta = torch.tanh(self.wind_event_delta_head(event_feat)) * self.wind_event_delta_scale
        event_gate = torch.sigmoid(self.wind_event_gate_head(torch.cat([sst_feat, event_feat], dim=1)))
        event_contribution = event_gate * event_delta
        return event_contribution, event_gate, event_delta

    def forward(
        self,
        x: torch.Tensor,
        last_sst: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        if last_sst is None:
            raise ValueError(f"prediction_mode={self.prediction_mode} requires last_sst.")
        if last_sst.ndim == 3:
            last_sst = last_sst[:, None]

        state = self._state_input(x)
        sst_feat = self.sst_backbone(state, modulation_features=self._sla_modulation_features(x))
        base_delta = self.base_delta_head(sst_feat)

        if self.prediction_mode == "residual":
            event = self._wind_event_correction(x, sst_feat)
            event_contribution = event[0] if event is not None else base_delta.new_zeros(base_delta.shape)
            pred = (last_sst + base_delta + event_contribution)[:, :, None]
            if return_components:
                components = {"pred": pred, "base_delta": base_delta[:, :, None]}
                if event is not None:
                    components.update(
                        {
                            "wind_event_contribution": event[0][:, :, None],
                            "wind_event_gate": event[1][:, :, None],
                            "wind_event_delta": event[2][:, :, None],
                        }
                    )
                return components
            return pred

        dyn_feat = self.dyn_backbone(self._dynamic_proxy(x))
        gate_input = torch.cat([sst_feat, dyn_feat], dim=1)

        if self.prediction_mode == "gated_residual":
            dyn_delta = self.dyn_delta_head(dyn_feat) * self.dyn_delta_scale
            gate = torch.sigmoid(self.gate_head(gate_input))
            contribution = gate * dyn_delta
            event = self._wind_event_correction(x, sst_feat)
            event_contribution = event[0] if event is not None else contribution.new_zeros(contribution.shape)
            pred = (last_sst + base_delta + contribution + event_contribution)[:, :, None]
            if return_components:
                components = {
                    "pred": pred,
                    "base_delta": base_delta[:, :, None],
                    "dyn_delta": dyn_delta[:, :, None],
                    "gate": gate[:, :, None],
                    "odam_contribution": contribution[:, :, None],
                }
                if event is not None:
                    components.update(
                        {
                            "wind_event_contribution": event[0][:, :, None],
                            "wind_event_gate": event[1][:, :, None],
                            "wind_event_delta": event[2][:, :, None],
                        }
                    )
                return components
            return pred

        warm_gate = torch.sigmoid(self.warm_gate_head(gate_input))
        cool_gate = torch.sigmoid(self.cool_gate_head(gate_input))
        warm_amp = F.softplus(self.warm_amp_head(dyn_feat)) * self.dyn_delta_scale
        cool_amp = F.softplus(self.cool_amp_head(dyn_feat)) * self.dyn_delta_scale
        warm_contribution = warm_gate * warm_amp
        cool_contribution = cool_gate * cool_amp
        contribution = warm_contribution - cool_contribution
        event = self._wind_event_correction(x, sst_feat)
        event_contribution = event[0] if event is not None else contribution.new_zeros(contribution.shape)
        pred = (last_sst + base_delta + contribution + event_contribution)[:, :, None]

        if return_components:
            components = {
                "pred": pred,
                "base_delta": base_delta[:, :, None],
                "dyn_delta": contribution[:, :, None],
                "gate": torch.maximum(warm_gate, cool_gate)[:, :, None],
                "odam_contribution": contribution[:, :, None],
                "warm_gate": warm_gate[:, :, None],
                "cool_gate": cool_gate[:, :, None],
                "warm_amp": warm_amp[:, :, None],
                "cool_amp": cool_amp[:, :, None],
                "warm_contribution": warm_contribution[:, :, None],
                "cool_contribution": cool_contribution[:, :, None],
            }
            if event is not None:
                components.update(
                    {
                        "wind_event_contribution": event[0][:, :, None],
                        "wind_event_gate": event[1][:, :, None],
                        "wind_event_delta": event[2][:, :, None],
                    }
                )
            return components
        return pred

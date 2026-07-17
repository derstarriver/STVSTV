from __future__ import annotations

import math
from typing import Dict, List, Optional, Union

import torch
from torch import nn
import torch.nn.functional as F


def _grad_x(x: torch.Tensor) -> torch.Tensor:
    return F.pad((x[..., :, 2:] - x[..., :, :-2]) * 0.5, (1, 1, 0, 0), mode="replicate")


def _grad_y(x: torch.Tensor) -> torch.Tensor:
    return F.pad((x[..., 2:, :] - x[..., :-2, :]) * 0.5, (0, 0, 1, 1), mode="replicate")


class ConvEmbed(nn.Module):
    def __init__(self, in_ch: int, embed_dim: int, patch_size: int, dropout: float) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, embed_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=patch_size, stride=patch_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        y = self.proj(x.reshape(b * t, c, h, w))
        _, d, hp, wp = y.shape
        return y.reshape(b, t, d, hp, wp)


class OceanDynamicsModule(nn.Module):
    """Build dynamic proxy channels from SST, wind, and SLA."""

    def __init__(
        self,
        channel_to_idx: Dict[str, int],
        embed_dim: int,
        patch_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.channel_to_idx = channel_to_idx
        # u10, v10, sla, wind_speed, curl, div, sla_grad, u_geo, v_geo, adv_proxy
        self.embed = ConvEmbed(10, embed_dim, patch_size, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

        # Scale-free geostrophic proxies. Exact g/f scaling is omitted because
        # normalized SLA is used here; the model learns the regional scale.
        u_geo = -dsla_dy
        v_geo = dsla_dx
        adv_proxy = -(u_geo * _grad_x(sst) + v_geo * _grad_y(sst))

        dyn = torch.stack(
            [u10, v10, sla, wind_speed, curl, div, sla_grad, u_geo, v_geo, adv_proxy],
            dim=2,
        )
        return self.embed(dyn)


class HeatBudgetModule(nn.Module):
    def __init__(
        self,
        channel_to_idx: Dict[str, int],
        signs: Dict[str, float],
        embed_dim: int,
        patch_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.channel_to_idx = channel_to_idx
        self.signs = signs
        # ssr, str, slhf, sshf, qnet
        self.embed = ConvEmbed(5, embed_dim, patch_size, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = []
        qnet = 0.0
        for name in ("ssr", "str", "slhf", "sshf"):
            v = x[:, :, self.channel_to_idx[name]]
            parts.append(v)
            qnet = qnet + float(self.signs.get(name, 1.0)) * v
        parts.append(qnet)
        return self.embed(torch.stack(parts, dim=2))


class SaliencySelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, topk: Optional[int] = None) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.topk = topk
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.softmax(dim=-1)
        if self.topk is not None and self.topk > 0 and self.topk < n:
            vals, idx = torch.topk(attn, k=self.topk, dim=-1)
            filtered = torch.zeros_like(attn).scatter_(-1, idx, vals)
            attn = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        y = self.dropout(attn) @ v
        y = y.transpose(1, 2).reshape(b, n, d)
        return self.out(y)


class FactorizedSTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int, dropout: float, topk: Optional[int]) -> None:
        super().__init__()
        self.norm_s = nn.LayerNorm(dim)
        self.spatial = SaliencySelfAttention(dim, heads, dropout, topk)
        self.norm_t = nn.LayerNorm(dim)
        self.temporal = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_f = nn.LayerNorm(dim)
        hidden = dim * mlp_ratio
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B, T, S, D
        b, t, s, d = x.shape
        xs = self.norm_s(x).reshape(b * t, s, d)
        x = x + self.spatial(xs).reshape(b, t, s, d)

        xt = self.norm_t(x).transpose(1, 2).reshape(b * s, t, d)
        yt, _ = self.temporal(xt, xt, xt, need_weights=False)
        x = x + yt.reshape(b, s, t, d).transpose(1, 2)

        x = x + self.ffn(self.norm_f(x))
        return x


class STVDynamicsModel(nn.Module):
    def __init__(self, cfg: Dict, channel_names: List[str]) -> None:
        super().__init__()
        mcfg = cfg["model"]
        self.pred_len = int(cfg["data"]["pred_len"])
        self.channel_names = channel_names
        self.channel_to_idx = {name: i for i, name in enumerate(channel_names)}
        dim = int(mcfg["embed_dim"])
        patch = int(mcfg["patch_size"])
        dropout = float(mcfg.get("dropout", 0.0))
        self.prediction_mode = str(mcfg.get("prediction_mode", "direct"))
        if self.prediction_mode not in {"direct", "residual", "gated_residual", "signed_gated_residual"}:
            raise ValueError(f"Unsupported prediction_mode: {self.prediction_mode}")

        self.sst_embed = ConvEmbed(1, dim, patch, dropout)
        self.residual_source = str(mcfg.get("residual_source", "sst"))
        if self.residual_source not in {"sst", "all"}:
            raise ValueError(f"Unsupported residual_source: {self.residual_source}")
        if self.residual_source == "all":
            self.all_embed = ConvEmbed(len(channel_names), dim, patch, dropout)
        self.use_dynamics = bool(mcfg.get("use_dynamics", True))
        self.use_heat_budget = bool(mcfg.get("use_heat_budget", False))
        if self.prediction_mode in {"gated_residual", "signed_gated_residual"} and not self.use_dynamics:
            raise ValueError(f"prediction_mode={self.prediction_mode} requires model.use_dynamics=true")

        fusion_parts = 1
        if self.use_dynamics:
            self.dynamics = OceanDynamicsModule(self.channel_to_idx, dim, patch, dropout)
            fusion_parts += 1
        if self.use_heat_budget:
            self.heat = HeatBudgetModule(
                self.channel_to_idx,
                mcfg.get("heat_qnet_signs", {}),
                dim,
                patch,
                dropout,
            )
            fusion_parts += 1

        if self.prediction_mode == "direct":
            self.fuse = nn.Linear(dim * fusion_parts, dim)
        self.blocks = nn.ModuleList(
            [
                FactorizedSTBlock(
                    dim=dim,
                    heads=int(mcfg["num_heads"]),
                    mlp_ratio=int(mcfg.get("mlp_ratio", 4)),
                    dropout=dropout,
                    topk=mcfg.get("saliency_topk"),
                )
                for _ in range(int(mcfg["depth"]))
            ]
        )
        self.norm = nn.LayerNorm(dim)
        if self.prediction_mode == "direct":
            self.head = self._make_head(dim, self.pred_len)
        elif self.prediction_mode == "residual":
            self.base_delta_head = self._make_head(dim, self.pred_len)
        elif self.prediction_mode == "gated_residual":
            gr_cfg = mcfg.get("gated_residual", {})
            self.dyn_delta_scale = float(gr_cfg.get("dyn_delta_scale", 1.0))
            self.base_delta_head = self._make_head(dim, self.pred_len)
            self.dyn_delta_head = self._make_head(dim, self.pred_len)
            self.gate_head = self._make_head(dim * 2, self.pred_len)
            gate_bias = float(gr_cfg.get("gate_init_bias", -2.0))
            final_gate = self.gate_head[-1]
            if isinstance(final_gate, nn.Conv2d):
                nn.init.constant_(final_gate.bias, gate_bias)
        else:
            sgr_cfg = mcfg.get("signed_gated_residual", {})
            self.dyn_delta_scale = float(sgr_cfg.get("dyn_delta_scale", 1.0))
            self.base_delta_head = self._make_head(dim, self.pred_len)
            self.warm_amp_head = self._make_head(dim, self.pred_len)
            self.cool_amp_head = self._make_head(dim, self.pred_len)
            self.warm_gate_head = self._make_head(dim * 2, self.pred_len)
            self.cool_gate_head = self._make_head(dim * 2, self.pred_len)
            gate_bias = float(sgr_cfg.get("gate_init_bias", -2.0))
            for gate_head in (self.warm_gate_head, self.cool_gate_head):
                final_gate = gate_head[-1]
                if isinstance(final_gate, nn.Conv2d):
                    nn.init.constant_(final_gate.bias, gate_bias)

    @staticmethod
    def _make_head(in_dim: int, out_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_dim, in_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(in_dim, out_dim, kernel_size=1),
        )

    def _run_blocks(self, z: torch.Tensor) -> torch.Tensor:
        b, t, _, hp, wp = z.shape
        z = z.permute(0, 1, 3, 4, 2).reshape(b, t, hp * wp, -1)
        for block in self.blocks:
            z = block(z)
        z = self.norm(z)
        return z[:, -1].reshape(b, hp, wp, -1).permute(0, 3, 1, 2)

    def forward(
        self,
        x: torch.Tensor,
        last_sst: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        _, _, _, h, w = x.shape
        sst = x[:, :, self.channel_to_idx["sst"] : self.channel_to_idx["sst"] + 1]
        sst_feat = self.sst_embed(sst)

        if self.prediction_mode in {"residual", "gated_residual", "signed_gated_residual"}:
            if last_sst is None:
                raise ValueError(f"prediction_mode={self.prediction_mode} requires last_sst. Use batch['last_sst'] when calling the model.")
            if last_sst.ndim == 3:
                last_sst = last_sst[:, None]

            residual_feat = self.all_embed(x) if self.residual_source == "all" else sst_feat
            sst_last = self._run_blocks(residual_feat)
            base_delta = self.base_delta_head(sst_last)
            base_delta = F.interpolate(base_delta, size=(h, w), mode="bilinear", align_corners=False)
            if self.prediction_mode == "residual":
                out = last_sst + base_delta
                pred = out[:, :, None, :, :]
                if return_components:
                    return {"pred": pred, "base_delta": base_delta[:, :, None, :, :]}
                return pred

            dyn_feat = self.dynamics(x)
            dyn_last = dyn_feat[:, -1]

            if self.prediction_mode == "gated_residual":
                dyn_delta = self.dyn_delta_head(dyn_last) * self.dyn_delta_scale
                gate = torch.sigmoid(self.gate_head(torch.cat([sst_last, dyn_last], dim=1)))

                dyn_delta = F.interpolate(dyn_delta, size=(h, w), mode="bilinear", align_corners=False)
                gate = F.interpolate(gate, size=(h, w), mode="bilinear", align_corners=False)

                contribution = gate * dyn_delta
                out = last_sst + base_delta + contribution
                pred = out[:, :, None, :, :]
                if return_components:
                    return {
                        "pred": pred,
                        "base_delta": base_delta[:, :, None, :, :],
                        "dyn_delta": dyn_delta[:, :, None, :, :],
                        "gate": gate[:, :, None, :, :],
                        "odam_contribution": contribution[:, :, None, :, :],
                    }
                return pred

            gate_input = torch.cat([sst_last, dyn_last], dim=1)
            warm_gate = torch.sigmoid(self.warm_gate_head(gate_input))
            cool_gate = torch.sigmoid(self.cool_gate_head(gate_input))
            warm_amp = F.softplus(self.warm_amp_head(dyn_last)) * self.dyn_delta_scale
            cool_amp = F.softplus(self.cool_amp_head(dyn_last)) * self.dyn_delta_scale

            warm_gate = F.interpolate(warm_gate, size=(h, w), mode="bilinear", align_corners=False)
            cool_gate = F.interpolate(cool_gate, size=(h, w), mode="bilinear", align_corners=False)
            warm_amp = F.interpolate(warm_amp, size=(h, w), mode="bilinear", align_corners=False)
            cool_amp = F.interpolate(cool_amp, size=(h, w), mode="bilinear", align_corners=False)

            warm_contribution = warm_gate * warm_amp
            cool_contribution = cool_gate * cool_amp
            contribution = warm_contribution - cool_contribution
            out = last_sst + base_delta + contribution
            pred = out[:, :, None, :, :]
            if return_components:
                return {
                    "pred": pred,
                    "base_delta": base_delta[:, :, None, :, :],
                    "dyn_delta": contribution[:, :, None, :, :],
                    "gate": torch.maximum(warm_gate, cool_gate)[:, :, None, :, :],
                    "odam_contribution": contribution[:, :, None, :, :],
                    "warm_gate": warm_gate[:, :, None, :, :],
                    "cool_gate": cool_gate[:, :, None, :, :],
                    "warm_amp": warm_amp[:, :, None, :, :],
                    "cool_amp": cool_amp[:, :, None, :, :],
                    "warm_contribution": warm_contribution[:, :, None, :, :],
                    "cool_contribution": cool_contribution[:, :, None, :, :],
                }
            return pred

        feats = [sst_feat]
        if self.use_dynamics:
            feats.append(self.dynamics(x))
        if self.use_heat_budget:
            feats.append(self.heat(x))

        z = torch.cat(feats, dim=2)  # B, T, D*fusion, Hp, Wp
        b, t, _, hp, wp = z.shape
        z = z.permute(0, 1, 3, 4, 2).reshape(b, t, hp * wp, -1)
        z = self.fuse(z)
        _, _, _, d = z.shape
        for block in self.blocks:
            z = block(z)
        z = self.norm(z)

        last = z[:, -1].reshape(b, hp, wp, d).permute(0, 3, 1, 2)
        out = self.head(last)
        out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        pred = out[:, :, None, :, :]
        if return_components:
            return {"pred": pred}
        return pred

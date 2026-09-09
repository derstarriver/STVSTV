from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F


def _valid_groups(channels: int, requested: int) -> int:
    requested = max(int(requested), 1)
    for groups in range(min(requested, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _triple(values: Sequence[int] | int) -> Tuple[int, int, int]:
    if isinstance(values, int):
        return (int(values), int(values), int(values))
    if len(values) != 3:
        raise ValueError(f"Expected a 3-value cuboid/window size, got {values}.")
    return (int(values[0]), int(values[1]), int(values[2]))


class ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, groups: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(_valid_groups(out_channels, groups), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int, groups: int) -> None:
        super().__init__()
        mid_dim = max(embed_dim // 2, 8)
        self.patch_size = int(patch_size)
        self.pre = ConvNormAct(in_channels, mid_dim, kernel_size=3, groups=groups)
        self.proj = nn.Sequential(
            nn.Conv2d(mid_dim, embed_dim, kernel_size=self.patch_size, stride=self.patch_size),
            nn.GroupNorm(_valid_groups(embed_dim, groups), embed_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pre(x))


class DeltaDecoder(nn.Module):
    def __init__(self, embed_dim: int, out_channels: int, groups: int) -> None:
        super().__init__()
        mid_dim = max(embed_dim // 2, 8)
        self.net = nn.Sequential(
            ConvNormAct(embed_dim, embed_dim, kernel_size=3, groups=groups),
            ConvNormAct(embed_dim, mid_dim, kernel_size=3, groups=groups),
            nn.Conv2d(mid_dim, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, output_size: Tuple[int, int]) -> torch.Tensor:
        y = self.net(x)
        if y.shape[-2:] != output_size:
            y = F.interpolate(y, size=output_size, mode="bilinear", align_corners=False)
        return y


class WindowAttention3D(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"embed_dim={dim} must be divisible by num_heads={num_heads}.")
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(float(dropout))
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_windows, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch_windows, tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = self.attn_drop(attn.softmax(dim=-1))
        y = (attn @ v).transpose(1, 2).reshape(batch_windows, tokens, channels)
        return self.proj_drop(self.proj(y))


def _pad_channels_last_3d(
    x: torch.Tensor,
    window_size: Tuple[int, int, int],
) -> Tuple[torch.Tensor, Tuple[int, int, int], Tuple[int, int, int]]:
    batch, time, height, width, channels = x.shape
    wt, wh, ww = window_size
    pad_t = (wt - time % wt) % wt
    pad_h = (wh - height % wh) % wh
    pad_w = (ww - width % ww) % ww
    original_shape = (time, height, width)
    if pad_t or pad_h or pad_w:
        x_cf = x.permute(0, 4, 1, 2, 3).contiguous()
        x_cf = F.pad(x_cf, (0, pad_w, 0, pad_h, 0, pad_t))
        x = x_cf.permute(0, 2, 3, 4, 1).contiguous()
    padded_shape = (x.shape[1], x.shape[2], x.shape[3])
    return x, original_shape, padded_shape


def _partition_windows_3d(x: torch.Tensor, window_size: Tuple[int, int, int]) -> torch.Tensor:
    batch, time, height, width, channels = x.shape
    wt, wh, ww = window_size
    x = x.reshape(batch, time // wt, wt, height // wh, wh, width // ww, ww, channels)
    x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
    return x.reshape(-1, wt * wh * ww, channels)


def _reverse_windows_3d(
    windows: torch.Tensor,
    window_size: Tuple[int, int, int],
    batch: int,
    padded_shape: Tuple[int, int, int],
    original_shape: Tuple[int, int, int],
) -> torch.Tensor:
    padded_t, padded_h, padded_w = padded_shape
    time, height, width = original_shape
    wt, wh, ww = window_size
    channels = windows.shape[-1]
    x = windows.reshape(batch, padded_t // wt, padded_h // wh, padded_w // ww, wt, wh, ww, channels)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
    x = x.reshape(batch, padded_t, padded_h, padded_w, channels)
    return x[:, :time, :height, :width, :]


class CuboidAttentionBlock(nn.Module):
    """Local cuboid attention plus axial temporal attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Tuple[int, int, int],
        dropout: float,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        hidden_mlp = max(int(round(dim * float(mlp_ratio))), dim)
        self.norm_cuboid = nn.LayerNorm(dim)
        self.local_conv = nn.Conv3d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.cuboid_attn = WindowAttention3D(dim, num_heads=num_heads, dropout=dropout)
        self.norm_time = nn.LayerNorm(dim)
        self.temporal_attn = nn.MultiheadAttention(dim, num_heads, dropout=float(dropout), batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_mlp),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_mlp, dim),
            nn.Dropout(float(dropout)),
        )
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, height, width, channels = x.shape

        y = self.norm_cuboid(x)
        y_conv = y.permute(0, 4, 1, 2, 3).contiguous()
        y = y + self.local_conv(y_conv).permute(0, 2, 3, 4, 1).contiguous()
        y, original_shape, padded_shape = _pad_channels_last_3d(y, self.window_size)
        windows = _partition_windows_3d(y, self.window_size)
        windows = self.cuboid_attn(windows)
        y = _reverse_windows_3d(windows, self.window_size, batch, padded_shape, original_shape)
        x = x + self.drop(y)

        y = self.norm_time(x)
        seq = y.permute(0, 2, 3, 1, 4).reshape(batch * height * width, time, channels)
        seq, _ = self.temporal_attn(seq, seq, seq, need_weights=False)
        y = seq.reshape(batch, height, width, time, channels).permute(0, 3, 1, 2, 4).contiguous()
        x = x + self.drop(y)

        y = self.mlp(self.norm_mlp(x))
        return x + y


class LeadTimeCrossAttentionDecoder(nn.Module):
    """Decode future latent states from encoded history at each spatial cell."""

    def __init__(self, input_len: int, pred_len: int, dim: int, num_heads: int, dropout: float, mlp_ratio: float) -> None:
        super().__init__()
        self.input_len = int(input_len)
        self.pred_len = int(pred_len)
        hidden_mlp = max(int(round(dim * float(mlp_ratio))), dim)
        self.lead_embed = nn.Parameter(torch.zeros(1, self.pred_len, dim))
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=float(dropout), batch_first=True)
        self.out_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_mlp),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_mlp, dim),
            nn.Dropout(float(dropout)),
        )
        nn.init.trunc_normal_(self.lead_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, height, width, channels = x.shape
        if time != self.input_len:
            raise ValueError(f"Expected encoded input_len={self.input_len}, got {time}.")
        memory = x.permute(0, 2, 3, 1, 4).reshape(batch * height * width, time, channels)
        last = memory[:, -1:, :].expand(-1, self.pred_len, -1)
        query = last + self.lead_embed.expand(memory.shape[0], -1, -1)
        attn, _ = self.cross_attn(
            self.query_norm(query),
            self.memory_norm(memory),
            self.memory_norm(memory),
            need_weights=False,
        )
        query = query + attn
        query = query + self.mlp(self.out_norm(query))
        return query.reshape(batch, height, width, self.pred_len, channels).permute(0, 3, 4, 1, 2).contiguous()


class EarthFormerLightSSTModel(nn.Module):
    """SST-only EarthFormer-light baseline with residual SSTA prediction."""

    def __init__(self, cfg: Dict, channel_names: List[str]) -> None:
        super().__init__()
        model_cfg = cfg["model"].get("earthformer", {})
        self.input_len = int(cfg["data"]["input_len"])
        self.pred_len = int(cfg["data"]["pred_len"])
        self.in_channels = len(channel_names)
        self.out_channels = int(model_cfg.get("out_channels", 1))
        self.prediction_mode = str(cfg["model"].get("prediction_mode", model_cfg.get("prediction_mode", "residual"))).lower()
        if self.prediction_mode not in {"direct", "residual"}:
            raise ValueError("EarthFormerLightSSTModel supports prediction_mode=direct or residual.")

        embed_dim = int(model_cfg.get("embed_dim", 64))
        depth = int(model_cfg.get("depth", 4))
        num_heads = int(model_cfg.get("num_heads", 4))
        dropout = float(model_cfg.get("dropout", 0.1))
        mlp_ratio = float(model_cfg.get("mlp_ratio", 2.0))
        groups = int(model_cfg.get("groups", 8))
        self.patch_size = int(model_cfg.get("patch_size", 4))
        window_size = _triple(model_cfg.get("cuboid_size", [5, 4, 4]))

        self.patch_embed = PatchEmbedding(self.in_channels, embed_dim, self.patch_size, groups)
        self.input_time_embed = nn.Parameter(torch.zeros(1, self.input_len, embed_dim, 1, 1))
        self.blocks = nn.ModuleList(
            CuboidAttentionBlock(embed_dim, num_heads, window_size, dropout=dropout, mlp_ratio=mlp_ratio)
            for _ in range(depth)
        )
        self.future_decoder = LeadTimeCrossAttentionDecoder(
            self.input_len,
            self.pred_len,
            embed_dim,
            num_heads,
            dropout=dropout,
            mlp_ratio=mlp_ratio,
        )
        self.delta_decoder = DeltaDecoder(embed_dim, self.out_channels, groups)
        nn.init.trunc_normal_(self.input_time_embed, std=0.02)

    def _pad_input(self, x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        pad_h = (self.patch_size - height % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - width % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        return x

    def _last_sst_anchor(
        self,
        last_sst: torch.Tensor | None,
        batch: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        if last_sst is None:
            raise ValueError("prediction_mode=residual requires last_sst.")
        if last_sst.ndim == 3:
            last_sst = last_sst[:, None]
        if last_sst.ndim != 4:
            raise ValueError(f"Expected last_sst shape [B,C,H,W] or [B,H,W], got {list(last_sst.shape)}.")
        if last_sst.shape[0] != batch or last_sst.shape[-2:] != (height, width):
            raise ValueError(
                f"Expected last_sst batch/spatial shape [{batch},*,{height},{width}], got {list(last_sst.shape)}."
            )
        if last_sst.shape[1] != self.out_channels:
            raise ValueError(
                f"Residual EarthFormer output_channels={self.out_channels} must match last_sst channels={last_sst.shape[1]}."
            )
        return last_sst[:, None]

    def forward(
        self,
        x: torch.Tensor,
        last_sst: torch.Tensor | None = None,
        return_components: bool = False,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        batch, time, channels, height, width = x.shape
        if time != self.input_len or channels != self.in_channels:
            raise ValueError(
                f"Expected input shape [B,{self.input_len},{self.in_channels},H,W], got {list(x.shape)}"
            )

        z = x.reshape(batch * time, channels, height, width)
        z = self._pad_input(z)
        z = self.patch_embed(z)
        _, embed_dim, latent_h, latent_w = z.shape
        z = z.reshape(batch, time, embed_dim, latent_h, latent_w)
        z = z + self.input_time_embed[:, :time]
        z = z.permute(0, 1, 3, 4, 2).contiguous()
        for block in self.blocks:
            z = block(z)

        future = self.future_decoder(z)
        delta = future.reshape(batch * self.pred_len, embed_dim, latent_h, latent_w)
        delta = self.delta_decoder(delta, output_size=(height, width))
        delta = delta.reshape(batch, self.pred_len, self.out_channels, height, width)

        pred = delta
        anchor = None
        if self.prediction_mode == "residual":
            anchor = self._last_sst_anchor(last_sst, batch, height, width)
            pred = anchor + delta

        if return_components:
            components = {"pred": pred, "earthformer_delta": delta}
            if anchor is not None:
                components["earthformer_anchor"] = anchor.expand_as(pred)
            return components
        return pred

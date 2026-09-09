from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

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
        raise ValueError(f"Expected a 3-value cuboid size, got {values}.")
    return (int(values[0]), int(values[1]), int(values[2]))


def _as_list(values: Optional[Sequence[int]], length: int, default: int) -> List[int]:
    if values is None:
        return [default] * length
    if len(values) != length:
        raise ValueError(f"Expected list of length {length}, got {values}.")
    return [int(v) for v in values]


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 8,
        padding: Optional[int] = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.GroupNorm(_valid_groups(out_channels, groups), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpatioTemporalPosEmbed(nn.Module):
    """Small learned positional signal that can be interpolated to any latent grid."""

    def __init__(self, dim: int, max_time: int, spatial_size: int = 32) -> None:
        super().__init__()
        self.time_embed = nn.Parameter(torch.zeros(1, max_time, dim, 1, 1))
        self.spatial_embed = nn.Parameter(torch.zeros(1, dim, spatial_size, spatial_size))
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        nn.init.trunc_normal_(self.spatial_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, H, W, C]
        _, time, height, width, _ = x.shape
        t = self.time_embed[:, :time].permute(0, 1, 3, 4, 2)
        s = F.interpolate(self.spatial_embed, size=(height, width), mode="bilinear", align_corners=False)
        s = s.permute(0, 2, 3, 1)[:, None]
        return x + t + s


class InitialEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        patch_size: int,
        conv_layers: int,
        groups: int,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        hidden = out_channels
        for idx in range(max(int(conv_layers), 0)):
            layers.append(ConvNormAct(in_channels if idx == 0 else hidden, hidden, kernel_size=3, groups=groups))
        if not layers:
            layers.append(ConvNormAct(in_channels, hidden, kernel_size=3, groups=groups))
        self.pre = nn.Sequential(*layers)
        self.patch_size = int(patch_size)
        self.patch = ConvNormAct(
            hidden,
            out_channels,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            groups=groups,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, T, C, H, W] -> [B, T, H', W', C']
        batch, time, channels, height, width = x.shape
        y = x.reshape(batch * time, channels, height, width)
        pad_h = (self.patch_size - height % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - width % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            y = F.pad(y, (0, pad_w, 0, pad_h))
        y = self.patch(self.pre(y))
        _, out_channels, latent_h, latent_w = y.shape
        return y.reshape(batch, time, out_channels, latent_h, latent_w).permute(0, 1, 3, 4, 2).contiguous()


class PatchDownsample(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, factor: int, groups: int) -> None:
        super().__init__()
        self.factor = int(factor)
        self.proj = ConvNormAct(in_dim, out_dim, kernel_size=self.factor, stride=self.factor, groups=groups, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, height, width, channels = x.shape
        y = x.reshape(batch * time, height, width, channels).permute(0, 3, 1, 2).contiguous()
        pad_h = (self.factor - height % self.factor) % self.factor
        pad_w = (self.factor - width % self.factor) % self.factor
        if pad_h or pad_w:
            y = F.pad(y, (0, pad_w, 0, pad_h))
        y = self.proj(y)
        _, out_channels, out_h, out_w = y.shape
        return y.reshape(batch, time, out_channels, out_h, out_w).permute(0, 1, 3, 4, 2).contiguous()


class SpatialUpsample(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, groups: int) -> None:
        super().__init__()
        self.proj = ConvNormAct(in_dim, out_dim, kernel_size=3, groups=groups)

    def forward(self, x: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        batch, time, height, width, channels = x.shape
        y = x.reshape(batch * time, height, width, channels).permute(0, 3, 1, 2).contiguous()
        if (height, width) != target_hw:
            y = F.interpolate(y, size=target_hw, mode="bilinear", align_corners=False)
        y = self.proj(y)
        _, out_channels, out_h, out_w = y.shape
        return y.reshape(batch, time, out_channels, out_h, out_w).permute(0, 1, 3, 4, 2).contiguous()


class FinalDecoder(nn.Module):
    def __init__(self, in_dim: int, out_channels: int, conv_layers: int, groups: int) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        for _ in range(max(int(conv_layers), 1)):
            layers.append(ConvNormAct(in_dim, in_dim, kernel_size=3, groups=groups))
        layers.append(nn.Conv2d(in_dim, out_channels, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, output_hw: Tuple[int, int]) -> torch.Tensor:
        batch, time, height, width, channels = x.shape
        y = x.reshape(batch * time, height, width, channels).permute(0, 3, 1, 2).contiguous()
        if (height, width) != output_hw:
            y = F.interpolate(y, size=output_hw, mode="bilinear", align_corners=False)
        y = self.net(y)
        _, out_channels, out_h, out_w = y.shape
        return y.reshape(batch, time, out_channels, out_h, out_w)


class WindowAttention3D(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(float(dropout))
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
    _, time, height, width, _ = x.shape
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


class CuboidSelfAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Tuple[int, int, int],
        dropout: float,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        hidden = max(int(round(dim * float(mlp_ratio))), dim)
        self.window_size = window_size
        self.norm_cuboid = nn.LayerNorm(dim)
        self.local_conv = nn.Conv3d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.cuboid_attn = WindowAttention3D(dim, num_heads=num_heads, dropout=dropout)
        self.norm_time = nn.LayerNorm(dim)
        self.temporal_attn = nn.MultiheadAttention(dim, num_heads, dropout=float(dropout), batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, dim),
            nn.Dropout(float(dropout)),
        )
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, height, width, channels = x.shape
        y = self.norm_cuboid(x)
        y_conv = y.permute(0, 4, 1, 2, 3).contiguous()
        y = y + self.local_conv(y_conv).permute(0, 2, 3, 4, 1).contiguous()
        y, original_shape, padded_shape = _pad_channels_last_3d(y, self.window_size)
        windows = self.cuboid_attn(_partition_windows_3d(y, self.window_size))
        y = _reverse_windows_3d(windows, self.window_size, batch, padded_shape, original_shape)
        x = x + self.drop(y)

        y = self.norm_time(x)
        seq = y.permute(0, 2, 3, 1, 4).reshape(batch * height * width, time, channels)
        seq, _ = self.temporal_attn(seq, seq, seq, need_weights=False)
        y = seq.reshape(batch, height, width, time, channels).permute(0, 3, 1, 2, 4).contiguous()
        x = x + self.drop(y)
        return x + self.mlp(self.norm_mlp(x))


class TemporalCrossAttentionBlock(nn.Module):
    """Decoder cross-attention over encoder memory at each spatial cell."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float,
        mlp_ratio: float,
        cross_last_n_frames: Optional[int] = None,
    ) -> None:
        super().__init__()
        hidden = max(int(round(dim * float(mlp_ratio))), dim)
        self.cross_last_n_frames = cross_last_n_frames
        self.norm_q = nn.LayerNorm(dim)
        self.norm_mem = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=float(dropout), batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, dim),
            nn.Dropout(float(dropout)),
        )
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        batch, out_time, height, width, channels = x.shape
        if mem.shape[2:4] != (height, width):
            mem_cf = mem.permute(0, 1, 4, 2, 3).reshape(mem.shape[0] * mem.shape[1], mem.shape[-1], mem.shape[2], mem.shape[3])
            mem_cf = F.interpolate(mem_cf, size=(height, width), mode="bilinear", align_corners=False)
            mem = mem_cf.reshape(mem.shape[0], mem.shape[1], mem.shape[-1], height, width).permute(0, 1, 3, 4, 2).contiguous()
        if self.cross_last_n_frames is not None:
            mem = mem[:, -int(self.cross_last_n_frames):]
        mem_time = mem.shape[1]
        q = self.norm_q(x).permute(0, 2, 3, 1, 4).reshape(batch * height * width, out_time, channels)
        kv = self.norm_mem(mem).permute(0, 2, 3, 1, 4).reshape(batch * height * width, mem_time, channels)
        y, _ = self.cross_attn(q, kv, kv, need_weights=False)
        y = y.reshape(batch, height, width, out_time, channels).permute(0, 3, 1, 2, 4).contiguous()
        x = x + self.drop(y)
        return x + self.mlp(self.norm_mlp(x))


class EncoderStage(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: Tuple[int, int, int],
        dropout: float,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            CuboidSelfAttentionBlock(dim, num_heads, window_size, dropout=dropout, mlp_ratio=mlp_ratio)
            for _ in range(depth)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class DecoderStage(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        self_window_size: Tuple[int, int, int],
        dropout: float,
        mlp_ratio: float,
        cross_last_n_frames: Optional[int],
    ) -> None:
        super().__init__()
        depth = max(int(depth), 1)
        self.self_blocks = nn.ModuleList(
            CuboidSelfAttentionBlock(dim, num_heads, self_window_size, dropout=dropout, mlp_ratio=mlp_ratio)
            for _ in range(depth)
        )
        self.cross_blocks = nn.ModuleList(
            TemporalCrossAttentionBlock(
                dim,
                num_heads,
                dropout=dropout,
                mlp_ratio=mlp_ratio,
                cross_last_n_frames=cross_last_n_frames,
            )
            for _ in range(depth)
        )

    def forward(self, x: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        for self_block, cross_block in zip(self.self_blocks, self.cross_blocks):
            x = self_block(x)
            x = cross_block(x, mem)
        return x


class EarthFormerSTVModel(nn.Module):
    """Official-style EarthFormer baseline adapted to the STV training API."""

    def __init__(self, cfg: Dict, channel_names: List[str]) -> None:
        super().__init__()
        model_cfg = cfg["model"].get("earthformer_stv", cfg["model"].get("earthformer", {}))
        self.input_len = int(cfg["data"]["input_len"])
        self.pred_len = int(cfg["data"]["pred_len"])
        self.in_channels = len(channel_names)
        self.out_channels = int(model_cfg.get("out_channels", 1))
        self.prediction_mode = str(cfg["model"].get("prediction_mode", model_cfg.get("prediction_mode", "residual"))).lower()
        if self.prediction_mode not in {"direct", "residual"}:
            raise ValueError("EarthFormerSTVModel supports prediction_mode=direct or residual.")

        base_units = int(model_cfg.get("base_units", 64))
        enc_depth = _as_list(model_cfg.get("enc_depth"), len(model_cfg.get("enc_depth", [1, 1])), 1)
        num_stages = len(enc_depth)
        dec_depth = _as_list(model_cfg.get("dec_depth"), num_stages, 1)
        block_units = model_cfg.get("block_units")
        if block_units is None:
            block_units = [base_units * (2 ** idx) for idx in range(num_stages)]
        block_units = _as_list(block_units, num_stages, base_units)

        num_heads = int(model_cfg.get("num_heads", 4))
        dropout = float(model_cfg.get("dropout", model_cfg.get("ffn_drop", 0.1)))
        mlp_ratio = float(model_cfg.get("mlp_ratio", 2.0))
        groups = int(model_cfg.get("groups", 8))
        initial_patch_size = int(model_cfg.get("initial_patch_size", 4))
        initial_conv_layers = int(model_cfg.get("initial_conv_layers", 2))
        final_conv_layers = int(model_cfg.get("final_conv_layers", 2))
        downsample = int(model_cfg.get("downsample", 2))
        self.z_init_method = str(model_cfg.get("z_init_method", "last")).lower()
        if self.z_init_method not in {"zeros", "nearest_interp", "last", "mean"}:
            raise ValueError("z_init_method must be one of zeros, nearest_interp, last, mean.")
        cross_last_n_frames = model_cfg.get("cross_last_n_frames")
        if cross_last_n_frames is not None:
            cross_last_n_frames = int(cross_last_n_frames)

        enc_window = _triple(model_cfg.get("enc_cuboid_size", model_cfg.get("cuboid_size", [5, 4, 4])))
        dec_window = _triple(model_cfg.get("dec_cuboid_size", model_cfg.get("cuboid_size", [4, 4, 4])))
        pos_spatial_size = int(model_cfg.get("pos_spatial_size", 32))

        self.initial_encoder = InitialEncoder(
            self.in_channels,
            block_units[0],
            patch_size=initial_patch_size,
            conv_layers=initial_conv_layers,
            groups=groups,
        )
        self.enc_pos = nn.ModuleList(
            SpatioTemporalPosEmbed(dim, self.input_len, spatial_size=pos_spatial_size)
            for dim in block_units
        )
        self.encoder_stages = nn.ModuleList(
            EncoderStage(
                dim,
                depth=enc_depth[idx],
                num_heads=num_heads,
                window_size=enc_window,
                dropout=dropout,
                mlp_ratio=mlp_ratio,
            )
            for idx, dim in enumerate(block_units)
        )
        self.downsamples = nn.ModuleList(
            PatchDownsample(block_units[idx], block_units[idx + 1], factor=downsample, groups=groups)
            for idx in range(num_stages - 1)
        )

        self.z_proj = nn.Linear(block_units[-1], block_units[-1])
        self.dec_pos = nn.ModuleList(
            SpatioTemporalPosEmbed(dim, self.pred_len, spatial_size=pos_spatial_size)
            for dim in block_units
        )
        self.decoder_stages = nn.ModuleList(
            DecoderStage(
                dim,
                depth=dec_depth[idx],
                num_heads=num_heads,
                self_window_size=dec_window,
                dropout=dropout,
                mlp_ratio=mlp_ratio,
                cross_last_n_frames=cross_last_n_frames,
            )
            for idx, dim in enumerate(block_units)
        )
        self.upsamples = nn.ModuleList(
            SpatialUpsample(block_units[idx + 1], block_units[idx], groups=groups)
            for idx in range(num_stages - 1)
        )
        self.final_decoder = FinalDecoder(block_units[0], self.out_channels, conv_layers=final_conv_layers, groups=groups)

    def _initial_z(self, final_mem: torch.Tensor) -> torch.Tensor:
        batch = final_mem.shape[0]
        if self.z_init_method == "zeros":
            z = torch.zeros(
                (batch, self.pred_len, final_mem.shape[2], final_mem.shape[3], final_mem.shape[4]),
                dtype=final_mem.dtype,
                device=final_mem.device,
            )
        elif self.z_init_method == "nearest_interp":
            z = F.interpolate(
                final_mem.permute(0, 4, 1, 2, 3),
                size=(self.pred_len, final_mem.shape[2], final_mem.shape[3]),
                mode="nearest",
            ).permute(0, 2, 3, 4, 1).contiguous()
        elif self.z_init_method == "last":
            z = final_mem[:, -1:].expand(-1, self.pred_len, -1, -1, -1).contiguous()
        elif self.z_init_method == "mean":
            z = final_mem.mean(dim=1, keepdim=True).expand(-1, self.pred_len, -1, -1, -1).contiguous()
        else:
            raise NotImplementedError(self.z_init_method)
        return self.z_proj(z)

    def _last_sst_anchor(
        self,
        last_sst: Optional[torch.Tensor],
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
        last_sst: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        batch, time, channels, height, width = x.shape
        if time != self.input_len or channels != self.in_channels:
            raise ValueError(f"Expected input shape [B,{self.input_len},{self.in_channels},H,W], got {list(x.shape)}")

        h = self.initial_encoder(x)
        memories: List[torch.Tensor] = []
        for idx, stage in enumerate(self.encoder_stages):
            h = self.enc_pos[idx](h)
            h = stage(h)
            memories.append(h)
            if idx < len(self.downsamples):
                h = self.downsamples[idx](h)

        z = self._initial_z(memories[-1])
        for stage_idx in range(len(self.decoder_stages) - 1, -1, -1):
            if z.shape[2:4] != memories[stage_idx].shape[2:4]:
                raise RuntimeError(
                    f"Decoder latent spatial shape {list(z.shape[2:4])} does not match memory {list(memories[stage_idx].shape[2:4])}."
                )
            z = self.dec_pos[stage_idx](z)
            z = self.decoder_stages[stage_idx](z, memories[stage_idx])
            if stage_idx > 0:
                z = self.upsamples[stage_idx - 1](z, target_hw=memories[stage_idx - 1].shape[2:4])

        delta = self.final_decoder(z, output_hw=(height, width))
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

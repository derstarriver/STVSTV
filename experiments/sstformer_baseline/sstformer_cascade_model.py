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


def _pair(value: int | Sequence[int]) -> Tuple[int, int]:
    if isinstance(value, int):
        return int(value), int(value)
    if len(value) != 2:
        raise ValueError(f"Expected a 2-value pair, got {value}.")
    return int(value[0]), int(value[1])


def _pad_to_multiple(x: torch.Tensor, multiple: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    height, width = x.shape[-2:]
    pad_h = (int(multiple) - height % int(multiple)) % int(multiple)
    pad_w = (int(multiple) - width % int(multiple)) % int(multiple)
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    return x, (height, width)


def _build_2d_sincos_pos_embed(
    height: int,
    width: int,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if channels % 4 != 0:
        return torch.zeros((1, height, width, channels), device=device, dtype=dtype)
    quarter = channels // 4
    omega = torch.arange(quarter, device=device, dtype=dtype)
    omega = 1.0 / (10000 ** (omega / max(quarter, 1)))
    y = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype)
    x = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype)
    yy = y[:, None] * omega[None, :]
    xx = x[:, None] * omega[None, :]
    y_embed = torch.cat([torch.sin(yy), torch.cos(yy)], dim=-1)[:, None, :].expand(height, width, 2 * quarter)
    x_embed = torch.cat([torch.sin(xx), torch.cos(xx)], dim=-1)[None, :, :].expand(height, width, 2 * quarter)
    return torch.cat([y_embed, x_embed], dim=-1)[None]


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    batch, height, width, channels = x.shape
    ws = int(window_size)
    x = x.reshape(batch, height // ws, ws, width // ws, ws, channels)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.reshape(-1, ws * ws, channels)


def _window_reverse(windows: torch.Tensor, window_size: int, batch: int, height: int, width: int) -> torch.Tensor:
    ws = int(window_size)
    channels = windows.shape[-1]
    x = windows.reshape(batch, height // ws, width // ws, ws, ws, channels)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.reshape(batch, height, width, channels)


def _pad_channels_last(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    batch, height, width, channels = x.shape
    ws = int(window_size)
    pad_h = (ws - height % ws) % ws
    pad_w = (ws - width % ws) % ws
    if pad_h or pad_w:
        x_cf = x.permute(0, 3, 1, 2).contiguous()
        x_cf = F.pad(x_cf, (0, pad_w, 0, pad_h))
        x = x_cf.permute(0, 2, 3, 1).contiguous()
    return x, (height, width)


def _shifted_window_mask(height: int, width: int, window_size: int, shift_size: int, device: torch.device) -> torch.Tensor:
    if shift_size <= 0:
        raise ValueError("shift_size must be positive when building a shifted-window mask.")
    ws = int(window_size)
    shift = int(shift_size)
    img_mask = torch.zeros((1, height, width, 1), device=device)
    h_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
    w_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
    count = 0
    for h_slice in h_slices:
        for w_slice in w_slices:
            img_mask[:, h_slice, w_slice, :] = count
            count += 1
    mask_windows = _window_partition(img_mask, ws).squeeze(-1)
    attn_mask = mask_windows[:, None, :] - mask_windows[:, :, None]
    return attn_mask.masked_fill(attn_mask != 0, float("-inf")).masked_fill(attn_mask == 0, 0.0)


class ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(out_channels, groups), out_channels),
            nn.GELU(),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(float(dropout)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int, groups: int, dropout: float) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        mid_dim = max(embed_dim // 2, 16)
        self.pre = ConvNormAct(in_channels, mid_dim, groups=groups, dropout=dropout)
        self.proj = nn.Sequential(
            nn.Conv2d(mid_dim, embed_dim, kernel_size=self.patch_size, stride=self.patch_size),
            nn.GroupNorm(_valid_groups(embed_dim, groups), embed_dim),
            nn.GELU(),
        )
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, window: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        batch, time, channels, height, width = window.shape
        x = window.reshape(batch, time * channels, height, width)
        x, original_size = _pad_to_multiple(x, self.patch_size)
        x = self.proj(self.pre(x))
        x = x.permute(0, 2, 3, 1).contiguous()
        return self.dropout(x), original_size


class WindowAttention2D(nn.Module):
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

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_windows, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch_windows, tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        if mask is not None:
            num_windows = mask.shape[0]
            attn = attn.reshape(batch_windows // num_windows, num_windows, self.num_heads, tokens, tokens)
            attn = attn + mask[None, :, None, :, :].to(dtype=attn.dtype)
            attn = attn.reshape(-1, self.num_heads, tokens, tokens)
        attn = self.attn_drop(attn.softmax(dim=-1))
        y = (attn @ v).transpose(1, 2).reshape(batch_windows, tokens, channels)
        return self.proj_drop(self.proj(y))


class ShiftedWindowBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        shift_size: int,
        dropout: float,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        hidden_dim = max(int(round(dim * float(mlp_ratio))), dim)
        self.norm_attn = nn.LayerNorm(dim)
        self.local_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.attn = WindowAttention2D(dim, num_heads=num_heads, dropout=dropout)
        self.drop = nn.Dropout(float(dropout))
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, height, width, channels = x.shape
        y = self.norm_attn(x)
        y = y + self.local_conv(y.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1).contiguous()
        y, original_size = _pad_channels_last(y, self.window_size)
        padded_h, padded_w = y.shape[1], y.shape[2]
        shift = self.shift_size if min(padded_h, padded_w) > self.window_size else 0
        mask = None
        if shift > 0:
            y = torch.roll(y, shifts=(-shift, -shift), dims=(1, 2))
            mask = _shifted_window_mask(padded_h, padded_w, self.window_size, shift, y.device)
        windows = _window_partition(y, self.window_size)
        windows = self.attn(windows, mask=mask)
        y = _window_reverse(windows, self.window_size, batch, padded_h, padded_w)
        if shift > 0:
            y = torch.roll(y, shifts=(shift, shift), dims=(1, 2))
        y = y[:, : original_size[0], : original_size[1], :]
        x = x + self.drop(y)
        return x + self.mlp(self.norm_mlp(x))


class FusionBlock(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, groups: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvNormAct(in_channels, hidden_channels, groups=groups, dropout=dropout),
            ConvNormAct(hidden_channels, hidden_channels, groups=groups, dropout=dropout),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SSTFormerStage(nn.Module):
    def __init__(
        self,
        input_len: int,
        in_channels: int,
        stage_len: int,
        max_pred_len: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        patch_size: int,
        window_size: int,
        mlp_ratio: float,
        dropout: float,
        groups: int,
        fusion_channels: int,
        lead_embed_dim: int,
    ) -> None:
        super().__init__()
        self.stage_len = int(stage_len)
        self.patch_size = int(patch_size)
        self.fusion_channels = int(fusion_channels)
        self.lead_embed = nn.Parameter(torch.zeros(max_pred_len, int(lead_embed_dim)))
        self.patch_embed = PatchEmbedding(input_len * in_channels, embed_dim, patch_size, groups=groups, dropout=dropout)
        blocks: List[nn.Module] = []
        for idx in range(int(depth)):
            shift = 0 if idx % 2 == 0 else int(window_size) // 2
            blocks.append(
                ShiftedWindowBlock(
                    embed_dim,
                    num_heads=num_heads,
                    window_size=int(window_size),
                    shift_size=shift,
                    dropout=dropout,
                    mlp_ratio=mlp_ratio,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        out_channels = self.stage_len * (self.fusion_channels + 1) * self.patch_size * self.patch_size
        self.recovery = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, out_channels))
        fusion_in = self.fusion_channels + 3 + int(lead_embed_dim)
        self.fusion = FusionBlock(fusion_in, max(self.fusion_channels, 16), groups=groups, dropout=dropout)
        nn.init.trunc_normal_(self.lead_embed, std=0.02)
        nn.init.trunc_normal_(self.recovery[-1].weight, std=1e-3)
        nn.init.zeros_(self.recovery[-1].bias)

    def _recover_maps(self, tokens: torch.Tensor, original_size: Tuple[int, int]) -> torch.Tensor:
        batch, token_h, token_w, _ = tokens.shape
        patch = self.patch_size
        channels = self.fusion_channels + 1
        y = self.recovery(tokens)
        y = y.reshape(batch, token_h, token_w, self.stage_len, channels, patch, patch)
        y = y.permute(0, 3, 4, 1, 5, 2, 6).contiguous()
        y = y.reshape(batch, self.stage_len, channels, token_h * patch, token_w * patch)
        height, width = original_size
        return y[..., :height, :width]

    def forward(
        self,
        window: torch.Tensor,
        current: torch.Tensor,
        last_observed: torch.Tensor,
        stage_start_lead: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens, original_size = self.patch_embed(window)
        pos = _build_2d_sincos_pos_embed(
            tokens.shape[1],
            tokens.shape[2],
            tokens.shape[3],
            device=tokens.device,
            dtype=tokens.dtype,
        )
        tokens = tokens + pos
        for block in self.blocks:
            tokens = block(tokens)
        maps = self._recover_maps(tokens, original_size)

        preds = []
        deltas = []
        state = current
        for local_idx in range(self.stage_len):
            recovered = maps[:, local_idx]
            base_delta = recovered[:, :1]
            features = recovered[:, 1:]
            lead_code = self.lead_embed[stage_start_lead + local_idx].to(dtype=features.dtype)
            lead_map = lead_code[None, :, None, None].expand(features.shape[0], -1, features.shape[-2], features.shape[-1])
            correction = self.fusion(torch.cat([features, base_delta, state, last_observed, lead_map], dim=1))
            delta = base_delta + correction
            state = state + delta
            preds.append(state)
            deltas.append(delta)
        return torch.stack(preds, dim=1), torch.stack(deltas, dim=1)


class SSTFormerCascadeModel(nn.Module):
    """SSTFormer-inspired pure-SST baseline with lead-stage cascade rollout."""

    def __init__(self, cfg: Dict, channel_names: List[str]) -> None:
        super().__init__()
        data_cfg = cfg["data"]
        model_cfg = cfg.get("model", {})
        sstformer_cfg = model_cfg.get("sstformer", model_cfg.get("sstformer_cascade", {}))

        self.channel_names = list(channel_names)
        if self.channel_names != ["sst"]:
            raise ValueError(f"SSTFormerCascadeModel is currently a pure SST baseline; got channels={self.channel_names}.")
        self.input_len = int(data_cfg["input_len"])
        self.pred_len = int(data_cfg["pred_len"])
        self.prediction_mode = str(model_cfg.get("prediction_mode", "residual")).lower()
        if self.prediction_mode != "residual":
            raise ValueError("SSTFormerCascadeModel expects prediction_mode=residual.")
        self.detach_stage_feedback = bool(sstformer_cfg.get("detach_stage_feedback", False))

        runtime = cfg.get("_runtime", {})
        means = runtime.get("channel_stats_mean")
        stds = runtime.get("channel_stats_std")
        if means is None or stds is None:
            raise ValueError(
                "SSTFormer cascade feedback needs runtime channel stats. "
                "Use scripts/train.py, scripts/test.py, or scripts/diagnose.py."
            )
        self.register_buffer("sst_mean", torch.tensor(float(means[0]), dtype=torch.float32), persistent=False)
        self.register_buffer("sst_std", torch.tensor(max(float(stds[0]), 1e-6), dtype=torch.float32), persistent=False)

        stage_lengths = [int(v) for v in sstformer_cfg.get("stage_lengths", [2, 2, 3])]
        if sum(stage_lengths) != self.pred_len:
            raise ValueError(f"sum(model.sstformer.stage_lengths) must equal pred_len={self.pred_len}, got {stage_lengths}.")

        embed_dim = int(sstformer_cfg.get("embed_dim", 96))
        depth = int(sstformer_cfg.get("depth", 2))
        num_heads = int(sstformer_cfg.get("num_heads", 4))
        patch_size = int(sstformer_cfg.get("patch_size", 4))
        window_size = int(sstformer_cfg.get("window_size", 7))
        mlp_ratio = float(sstformer_cfg.get("mlp_ratio", 2.0))
        dropout = float(sstformer_cfg.get("dropout", 0.1))
        groups = int(sstformer_cfg.get("groups", 8))
        fusion_channels = int(sstformer_cfg.get("fusion_channels", 32))
        lead_embed_dim = int(sstformer_cfg.get("lead_embed_dim", 8))

        self.stages = nn.ModuleList(
            [
                SSTFormerStage(
                    input_len=self.input_len,
                    in_channels=len(self.channel_names),
                    stage_len=stage_len,
                    max_pred_len=self.pred_len,
                    embed_dim=embed_dim,
                    depth=depth,
                    num_heads=num_heads,
                    patch_size=patch_size,
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    groups=groups,
                    fusion_channels=fusion_channels,
                    lead_embed_dim=lead_embed_dim,
                )
                for stage_len in stage_lengths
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
        batch, time, channels, height, width = x.shape
        if time != self.input_len or channels != 1:
            raise ValueError(f"Expected input shape [B,{self.input_len},1,H,W], got {list(x.shape)}.")

        current = self._last_sst_anchor(x, last_sst)
        last_observed = current
        window = x
        preds = []
        deltas = []
        lead_offset = 0
        for stage in self.stages:
            stage_pred, stage_delta = stage(window, current, last_observed, lead_offset)
            preds.append(stage_pred)
            deltas.append(stage_delta)
            lead_offset += stage.stage_len
            current = stage_pred[:, -1]
            feedback = self._normalize_sst(stage_pred)
            if self.detach_stage_feedback:
                feedback = feedback.detach()
            window = torch.cat([window[:, stage.stage_len :], feedback], dim=1)

        pred = torch.cat(preds, dim=1)
        delta = torch.cat(deltas, dim=1)
        if pred.shape[1] != self.pred_len:
            raise RuntimeError(f"SSTFormer cascade produced {pred.shape[1]} steps, expected {self.pred_len}.")
        if return_components:
            return {"pred": pred, "sstformer_delta": delta}
        return pred

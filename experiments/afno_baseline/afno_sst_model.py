from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
from torch import nn
import torch.nn.functional as F


def _to_2tuple(value: int | Tuple[int, int] | List[int]) -> Tuple[int, int]:
    if isinstance(value, int):
        return int(value), int(value)
    if len(value) != 2:
        raise ValueError(f"Expected a 2-value tuple/list, got {value}.")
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


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int, dropout: float) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        x, original_size = _pad_to_multiple(x, self.patch_size)
        x = self.proj(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.norm(x)
        return self.dropout(x), original_size


class AFNO2D(nn.Module):
    """Adaptive Fourier token mixer for channels-last 2D token grids."""

    def __init__(
        self,
        dim: int,
        num_blocks: int,
        sparsity_threshold: float,
        hard_thresholding_fraction: float,
        hidden_factor: int,
    ) -> None:
        super().__init__()
        if dim % num_blocks != 0:
            raise ValueError(f"AFNO dim={dim} must be divisible by num_blocks={num_blocks}.")
        self.dim = int(dim)
        self.num_blocks = int(num_blocks)
        self.block_size = self.dim // self.num_blocks
        self.sparsity_threshold = float(sparsity_threshold)
        self.hard_thresholding_fraction = float(hard_thresholding_fraction)
        self.hidden_size_factor = int(hidden_factor)
        hidden = self.block_size * self.hidden_size_factor
        scale = 0.02

        self.w1 = nn.Parameter(scale * torch.randn(2, self.num_blocks, self.block_size, hidden))
        self.b1 = nn.Parameter(scale * torch.randn(2, self.num_blocks, hidden))
        self.w2 = nn.Parameter(scale * torch.randn(2, self.num_blocks, hidden, self.block_size))
        self.b2 = nn.Parameter(scale * torch.randn(2, self.num_blocks, self.block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = x
        batch, height, width, channels = x.shape
        x_ft = torch.fft.rfft2(x.float(), dim=(1, 2), norm="ortho")
        x_ft = x_ft.reshape(batch, height, width // 2 + 1, self.num_blocks, self.block_size)

        out = torch.zeros(
            batch,
            height,
            width // 2 + 1,
            self.num_blocks,
            self.block_size,
            device=x.device,
            dtype=torch.cfloat,
        )
        kept_h = max(1, int(round(height * self.hard_thresholding_fraction)))
        kept_w = max(1, int(round((width // 2 + 1) * self.hard_thresholding_fraction)))
        kept_h = min(kept_h, height)
        kept_w = min(kept_w, width // 2 + 1)

        x_sel = x_ft[:, :kept_h, :kept_w]
        real = x_sel.real
        imag = x_sel.imag
        hidden_real = F.gelu(
            torch.einsum("...bi,bio->...bo", real, self.w1[0])
            - torch.einsum("...bi,bio->...bo", imag, self.w1[1])
            + self.b1[0]
        )
        hidden_imag = F.gelu(
            torch.einsum("...bi,bio->...bo", imag, self.w1[0])
            + torch.einsum("...bi,bio->...bo", real, self.w1[1])
            + self.b1[1]
        )
        out_real = (
            torch.einsum("...bi,bio->...bo", hidden_real, self.w2[0])
            - torch.einsum("...bi,bio->...bo", hidden_imag, self.w2[1])
            + self.b2[0]
        )
        out_imag = (
            torch.einsum("...bi,bio->...bo", hidden_imag, self.w2[0])
            + torch.einsum("...bi,bio->...bo", hidden_real, self.w2[1])
            + self.b2[1]
        )
        out[:, :kept_h, :kept_w] = torch.complex(out_real, out_imag)
        out = out.reshape(batch, height, width // 2 + 1, channels)
        out = torch.view_as_complex(F.softshrink(torch.view_as_real(out), lambd=self.sparsity_threshold))
        x = torch.fft.irfft2(out, s=(height, width), dim=(1, 2), norm="ortho")
        return x.to(dtype=bias.dtype) + bias


class AFNOBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_blocks: int,
        mlp_ratio: float,
        dropout: float,
        sparsity_threshold: float,
        hard_thresholding_fraction: float,
        hidden_factor: int,
    ) -> None:
        super().__init__()
        hidden_dim = max(int(round(dim * float(mlp_ratio))), dim)
        self.norm1 = nn.LayerNorm(dim)
        self.filter = AFNO2D(
            dim=dim,
            num_blocks=num_blocks,
            sparsity_threshold=sparsity_threshold,
            hard_thresholding_fraction=hard_thresholding_fraction,
            hidden_factor=hidden_factor,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(float(dropout)),
        )
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        x = x + self.drop(self.filter(y) - y)
        x = x + self.mlp(self.norm2(x))
        return x


class SSTAFNOForecastModel(nn.Module):
    """SST-only AFNO baseline for multi-step anomaly residual forecasting."""

    def __init__(self, cfg: Dict, channel_names: List[str]) -> None:
        super().__init__()
        data_cfg = cfg["data"]
        model_cfg = cfg.get("model", {})
        afno_cfg = model_cfg.get("afno", model_cfg.get("sst_afno", {}))

        self.channel_names = list(channel_names)
        self.input_len = int(data_cfg["input_len"])
        self.pred_len = int(data_cfg["pred_len"])
        self.out_channels = int(afno_cfg.get("out_channels", 1))
        self.prediction_mode = str(model_cfg.get("prediction_mode", "residual")).lower()
        if self.prediction_mode not in {"direct", "residual"}:
            raise ValueError(f"sst_afno supports prediction_mode direct/residual, got {self.prediction_mode}.")
        if self.out_channels != 1:
            raise ValueError("Current SST diagnostics expect sst_afno.out_channels=1.")

        in_channels = self.input_len * len(channel_names)
        embed_dim = int(afno_cfg.get("embed_dim", 192))
        patch_size = int(afno_cfg.get("patch_size", 4))
        depth = int(afno_cfg.get("depth", 8))
        num_blocks = int(afno_cfg.get("num_blocks", 8))
        mlp_ratio = float(afno_cfg.get("mlp_ratio", 4.0))
        dropout = float(afno_cfg.get("dropout", 0.05))
        sparsity_threshold = float(afno_cfg.get("sparsity_threshold", 1e-2))
        hard_thresholding_fraction = float(afno_cfg.get("hard_thresholding_fraction", 1.0))
        hidden_factor = int(afno_cfg.get("hidden_size_factor", 1))

        self.patch_embed = PatchEmbedding(in_channels, embed_dim, patch_size=patch_size, dropout=dropout)
        self.blocks = nn.ModuleList(
            [
                AFNOBlock(
                    dim=embed_dim,
                    num_blocks=num_blocks,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    sparsity_threshold=sparsity_threshold,
                    hard_thresholding_fraction=hard_thresholding_fraction,
                    hidden_factor=hidden_factor,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, self.pred_len * self.out_channels * patch_size * patch_size)
        self.patch_size = patch_size

        head_scale = float(afno_cfg.get("head_init_scale", 1e-2))
        nn.init.trunc_normal_(self.head.weight, std=head_scale)
        nn.init.zeros_(self.head.bias)

    def _decode_patches(self, x: torch.Tensor, original_size: Tuple[int, int]) -> torch.Tensor:
        batch, token_h, token_w, channels = x.shape
        patch = self.patch_size
        x = self.head(self.norm(x))
        x = x.reshape(batch, token_h, token_w, self.pred_len * self.out_channels, patch, patch)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        x = x.reshape(batch, self.pred_len * self.out_channels, token_h * patch, token_w * patch)
        height, width = original_size
        x = x[..., :height, :width]
        return x.reshape(batch, self.pred_len, self.out_channels, height, width)

    def forward(
        self,
        x: torch.Tensor,
        last_sst: torch.Tensor | None = None,
        return_components: bool = False,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        batch, time, channels, height, width = x.shape
        if time != self.input_len:
            raise ValueError(f"Expected input_len={self.input_len}, got {time}.")
        flat = x.reshape(batch, time * channels, height, width)
        tokens, original_size = self.patch_embed(flat)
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
        delta_seq = self._decode_patches(tokens, original_size)

        if self.prediction_mode == "residual":
            if last_sst is None:
                last_sst = x[:, -1, :1]
            if last_sst.ndim == 3:
                last_sst = last_sst[:, None]
            pred = last_sst[:, None] + delta_seq
        else:
            pred = delta_seq

        if return_components:
            return {"pred": pred, "afno_delta": delta_seq}
        return pred

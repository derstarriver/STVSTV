from __future__ import annotations

from typing import Dict, List, Sequence

import torch
from torch import nn
import torch.nn.functional as F


def _valid_groups(channels: int, requested: int) -> int:
    requested = max(int(requested), 1)
    for groups in range(min(requested, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _valid_conv_groups(in_channels: int, out_channels: int, requested: int) -> int:
    requested = max(int(requested), 1)
    for groups in range(min(requested, in_channels, out_channels), 0, -1):
        if in_channels % groups == 0 and out_channels % groups == 0:
            return groups
    return 1


def _sampling_generator(num_layers: int, reverse: bool = False) -> List[bool]:
    samplings = ([False, True] * ((num_layers + 1) // 2))[:num_layers]
    return list(reversed(samplings)) if reverse else samplings


class BasicConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        upsampling: bool = False,
        groups: int = 8,
        act_norm: bool = True,
    ) -> None:
        super().__init__()
        self.act_norm = act_norm
        if upsampling:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * 4, kernel_size, stride=1, padding=padding),
                nn.PixelShuffle(2),
            )
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.norm = nn.GroupNorm(_valid_groups(out_channels, groups), out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.act_norm:
            y = self.act(self.norm(y))
        return y


class ConvSC(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        downsampling: bool = False,
        upsampling: bool = False,
        groups: int = 8,
    ) -> None:
        super().__init__()
        stride = 2 if downsampling else 1
        padding = (kernel_size - stride + 1) // 2 if not upsampling else kernel_size // 2
        self.conv = BasicConv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            upsampling=upsampling,
            groups=groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class SpatialEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, num_layers: int, kernel_size: int, groups: int) -> None:
        super().__init__()
        samplings = _sampling_generator(num_layers)
        layers = [
            ConvSC(
                in_channels,
                hidden_channels,
                kernel_size=kernel_size,
                downsampling=samplings[0],
                groups=groups,
            )
        ]
        layers.extend(
            ConvSC(
                hidden_channels,
                hidden_channels,
                kernel_size=kernel_size,
                downsampling=s,
                groups=groups,
            )
            for s in samplings[1:]
        )
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.layers[0](x)
        z = skip
        for layer in self.layers[1:]:
            z = layer(z)
        return z, skip


class SpatialDecoder(nn.Module):
    def __init__(self, hidden_channels: int, out_channels: int, num_layers: int, kernel_size: int, groups: int) -> None:
        super().__init__()
        samplings = _sampling_generator(num_layers, reverse=True)
        self.layers = nn.ModuleList(
            ConvSC(
                hidden_channels,
                hidden_channels,
                kernel_size=kernel_size,
                upsampling=s,
                groups=groups,
            )
            for s in samplings
        )
        self.readout = nn.Conv2d(hidden_channels, out_channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor | None = None,
        output_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        z = x
        for layer in self.layers[:-1]:
            z = layer(z)
        if skip is not None:
            if z.shape[-2:] != skip.shape[-2:]:
                z = F.interpolate(z, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            z = z + skip
        z = self.layers[-1](z)
        y = self.readout(z)
        if output_size is not None and y.shape[-2:] != output_size:
            y = F.interpolate(y, size=output_size, mode="bilinear", align_corners=False)
        return y


class GroupInceptionST(nn.Module):
    """SimVP IncepU block: 1x1 bottleneck followed by multi-scale group convolutions."""

    def __init__(
        self,
        in_channels: int,
        bottleneck_channels: int,
        out_channels: int,
        kernels: Sequence[int],
        groups: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, bottleneck_channels, kernel_size=1)
        self.branches = nn.ModuleList()
        for kernel in kernels:
            branch_groups = _valid_conv_groups(bottleneck_channels, out_channels, groups)
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        bottleneck_channels,
                        out_channels,
                        kernel_size=int(kernel),
                        padding=int(kernel) // 2,
                        groups=branch_groups,
                    ),
                    nn.GroupNorm(_valid_groups(out_channels, branch_groups), out_channels),
                    nn.SiLU(inplace=True),
                )
            )
        self.dropout = nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj(x)
        y = None
        for branch in self.branches:
            branch_out = branch(z)
            y = branch_out if y is None else y + branch_out
        return self.dropout(y)


class IncepUTranslator(nn.Module):
    """Latent temporal translator that maps input_len states to pred_len states."""

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        spatial_channels: int,
        hidden_channels: int,
        depth: int,
        kernels: Sequence[int],
        groups: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("SimVP IncepU translator requires depth >= 2.")
        self.input_len = int(input_len)
        self.pred_len = int(pred_len)
        self.spatial_channels = int(spatial_channels)
        channel_in = self.input_len * self.spatial_channels
        channel_out = self.pred_len * self.spatial_channels
        bottleneck = max(int(hidden_channels) // 2, 1)

        self.enc = nn.ModuleList()
        self.enc.append(GroupInceptionST(channel_in, bottleneck, hidden_channels, kernels, groups, dropout))
        for _ in range(1, depth):
            self.enc.append(GroupInceptionST(hidden_channels, bottleneck, hidden_channels, kernels, groups, dropout))

        self.dec = nn.ModuleList()
        self.dec.append(GroupInceptionST(hidden_channels, bottleneck, hidden_channels, kernels, groups, dropout))
        for _ in range(1, depth - 1):
            self.dec.append(GroupInceptionST(2 * hidden_channels, bottleneck, hidden_channels, kernels, groups, dropout))
        self.dec.append(GroupInceptionST(2 * hidden_channels, bottleneck, channel_out, kernels, groups, dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, channels, height, width = x.shape
        if time != self.input_len or channels != self.spatial_channels:
            raise ValueError(
                f"Expected latent shape [B,{self.input_len},{self.spatial_channels},H,W], "
                f"got {list(x.shape)}"
            )
        z = x.reshape(batch, time * channels, height, width)
        skips = []
        for idx, layer in enumerate(self.enc):
            z = layer(z)
            if idx < len(self.enc) - 1:
                skips.append(z)
        z = self.dec[0](z)
        for idx in range(1, len(self.dec)):
            z = torch.cat([z, skips[-idx]], dim=1)
            z = self.dec[idx](z)
        return z.reshape(batch, self.pred_len, self.spatial_channels, height, width)


class GatedSTABlock(nn.Module):
    """Lightweight gSTA-style block for latent spatial-temporal translation.

    Time is already mixed into channels by the translator projection. Each block
    then uses large-kernel spatial mixing, a data-dependent gate, and a channel
    MLP to decide which latent dynamics should pass through.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        groups: int,
        dropout: float,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        hidden_mlp = max(int(round(channels * float(mlp_ratio))), channels)
        kernel_size = int(kernel_size)
        if kernel_size % 2 == 0:
            raise ValueError("gSTA kernel_size must be odd.")
        self.norm1 = nn.GroupNorm(_valid_groups(channels, groups), channels)
        self.spatial_mixer = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2, groups=channels),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        self.value_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.local_gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        self.global_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        self.drop1 = nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity()
        self.norm2 = nn.GroupNorm(_valid_groups(channels, groups), channels)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_mlp, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity(),
            nn.Conv2d(hidden_mlp, channels, kernel_size=1),
        )
        self.drop2 = nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity()
        self.scale1 = nn.Parameter(torch.ones(1, channels, 1, 1) * 1e-2)
        self.scale2 = nn.Parameter(torch.ones(1, channels, 1, 1) * 1e-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm1(x)
        spatial = self.spatial_mixer(z)
        gate = torch.sigmoid(self.local_gate(z) + self.global_gate(z))
        x = x + self.scale1 * self.drop1(self.value_proj(spatial) * gate)
        z = self.norm2(x)
        return x + self.scale2 * self.drop2(self.mlp(z))


class GSTATranslator(nn.Module):
    """gSTA-style latent translator that maps input_len states to pred_len states."""

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        spatial_channels: int,
        hidden_channels: int,
        depth: int,
        kernel_size: int,
        groups: int,
        dropout: float,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("gSTA translator requires depth >= 1.")
        self.input_len = int(input_len)
        self.pred_len = int(pred_len)
        self.spatial_channels = int(spatial_channels)
        channel_in = self.input_len * self.spatial_channels
        channel_out = self.pred_len * self.spatial_channels

        self.input_proj = nn.Sequential(
            nn.Conv2d(channel_in, hidden_channels, kernel_size=1),
            nn.GroupNorm(_valid_groups(hidden_channels, groups), hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            GatedSTABlock(
                hidden_channels,
                kernel_size=kernel_size,
                groups=groups,
                dropout=dropout,
                mlp_ratio=mlp_ratio,
            )
            for _ in range(depth)
        )
        self.output_proj = nn.Sequential(
            nn.GroupNorm(_valid_groups(hidden_channels, groups), hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channel_out, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, channels, height, width = x.shape
        if time != self.input_len or channels != self.spatial_channels:
            raise ValueError(
                f"Expected latent shape [B,{self.input_len},{self.spatial_channels},H,W], "
                f"got {list(x.shape)}"
            )
        z = x.reshape(batch, time * channels, height, width)
        z = self.input_proj(z)
        for block in self.blocks:
            z = block(z)
        z = self.output_proj(z)
        return z.reshape(batch, self.pred_len, self.spatial_channels, height, width)


class SimVPSSTAnomalyModel(nn.Module):
    """Clean SimVP-style SST anomaly baseline.

    The model is intentionally independent from ODAM/SLA/wind modules. It uses the
    existing dataset anomaly mode and supports direct SSTA prediction or residual
    prediction anchored at the last observed SSTA.
    """

    def __init__(self, cfg: Dict, channel_names: List[str]) -> None:
        super().__init__()
        model_cfg = cfg["model"].get("simvp", {})
        self.input_len = int(cfg["data"]["input_len"])
        self.pred_len = int(cfg["data"]["pred_len"])
        self.in_channels = len(channel_names)
        self.out_channels = int(model_cfg.get("out_channels", 1))
        hidden_spatial = int(model_cfg.get("hid_S", 32))
        hidden_temporal = int(model_cfg.get("hid_T", 256))
        spatial_layers = int(model_cfg.get("N_S", 2))
        translator_depth = int(model_cfg.get("N_T", 6))
        groups = int(model_cfg.get("groups", 8))
        dropout = float(model_cfg.get("dropout", 0.1))
        kernels = tuple(int(k) for k in model_cfg.get("incep_kernels", [3, 5, 7, 11]))
        enc_kernel = int(model_cfg.get("spatio_kernel_enc", 3))
        dec_kernel = int(model_cfg.get("spatio_kernel_dec", 3))
        self.skip_mode = str(model_cfg.get("skip_mode", "last")).lower()
        self.prediction_mode = str(cfg["model"].get("prediction_mode", model_cfg.get("prediction_mode", "direct"))).lower()
        if self.prediction_mode not in {"direct", "residual"}:
            raise ValueError("SimVPSSTAnomalyModel supports prediction_mode=direct or residual.")
        translator_name = str(model_cfg.get("translator", model_cfg.get("model_type", "IncepU"))).lower()

        self.encoder = SpatialEncoder(self.in_channels, hidden_spatial, spatial_layers, enc_kernel, groups)
        if translator_name in {"incepu", "incep-u", "inception", "inceptionu"}:
            self.translator = IncepUTranslator(
                self.input_len,
                self.pred_len,
                hidden_spatial,
                hidden_temporal,
                translator_depth,
                kernels,
                groups,
                dropout,
            )
        elif translator_name in {"gsta", "simvp_gsta"}:
            self.translator = GSTATranslator(
                self.input_len,
                self.pred_len,
                hidden_spatial,
                hidden_temporal,
                translator_depth,
                int(model_cfg.get("gsta_kernel", model_cfg.get("spatial_kernel", 11))),
                groups,
                dropout,
                float(model_cfg.get("gsta_mlp_ratio", 2.0)),
            )
        else:
            raise ValueError(f"Unsupported simvp translator/model_type: {translator_name}")
        self.decoder = SpatialDecoder(hidden_spatial, self.out_channels, spatial_layers, dec_kernel, groups)

    def _future_skip(self, skip: torch.Tensor, batch: int, height: int, width: int) -> torch.Tensor | None:
        _, channels, skip_h, skip_w = skip.shape
        skip = skip.reshape(batch, self.input_len, channels, skip_h, skip_w)
        if self.skip_mode == "none":
            return None
        if self.skip_mode == "mean":
            base = skip.mean(dim=1)
        elif self.skip_mode == "last":
            base = skip[:, -1]
        else:
            raise ValueError(f"Unsupported simvp.skip_mode: {self.skip_mode}")
        return base[:, None].expand(batch, self.pred_len, channels, skip_h, skip_w).reshape(
            batch * self.pred_len, channels, skip_h, skip_w
        )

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
                f"Residual SimVP output_channels={self.out_channels} must match last_sst channels={last_sst.shape[1]}."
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
        latent, skip = self.encoder(z)
        _, hidden_channels, latent_h, latent_w = latent.shape
        latent = latent.reshape(batch, time, hidden_channels, latent_h, latent_w)
        future_latent = self.translator(latent)
        future_latent = future_latent.reshape(batch * self.pred_len, hidden_channels, latent_h, latent_w)
        future_skip = self._future_skip(skip, batch, height, width)
        pred = self.decoder(future_latent, future_skip, output_size=(height, width))
        pred = pred.reshape(batch, self.pred_len, self.out_channels, height, width)
        raw_pred = pred
        anchor = None
        if self.prediction_mode == "residual":
            anchor = self._last_sst_anchor(last_sst, batch, height, width)
            pred = anchor + raw_pred
        if return_components:
            components = {"pred": pred, "simvp_pred": pred}
            if self.prediction_mode == "residual":
                components.update({"simvp_delta": raw_pred, "simvp_anchor": anchor.expand_as(pred)})
            return components
        return pred

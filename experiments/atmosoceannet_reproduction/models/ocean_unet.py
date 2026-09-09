from __future__ import annotations

from typing import Any, Dict, Sequence

import torch
from torch import nn
import torch.nn.functional as F


def _normalization(name: str, channels: int, group_count: int) -> nn.Module:
    normalized = name.strip().lower()
    if normalized == "batch":
        return nn.BatchNorm2d(channels)
    if normalized == "group":
        groups = min(int(group_count), channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if normalized == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported model normalization: {name!r}")


class DoubleConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        normalization: str,
        group_count: int,
        dropout: float,
    ) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _normalization(normalization, out_channels, group_count),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers.extend(
            [
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                _normalization(normalization, out_channels, group_count),
                nn.ReLU(inplace=True),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        normalization: str,
        group_count: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(
                in_channels,
                out_channels,
                normalization=normalization,
                group_count=group_count,
                dropout=dropout,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Up(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        normalization: str,
        group_count: int,
        dropout: float,
        bilinear: bool,
    ) -> None:
        super().__init__()
        if bilinear:
            self.up: nn.Module = nn.Upsample(
                scale_factor=2,
                mode="bilinear",
                align_corners=False,
            )
            up_channels = in_channels
        else:
            self.up = nn.ConvTranspose2d(
                in_channels,
                in_channels // 2,
                kernel_size=2,
                stride=2,
            )
            up_channels = in_channels // 2
        self.fuse = DoubleConv(
            up_channels + skip_channels,
            out_channels,
            normalization=normalization,
            group_count=group_count,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([skip, x], dim=1))


class OceanUNet(nn.Module):
    """Five-level 2D U-Net with time maps folded into channels."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        channels: Sequence[int] = (16, 32, 64, 128, 256),
        normalization: str = "batch",
        group_count: int = 8,
        dropout: float = 0.0,
        bilinear: bool = True,
    ) -> None:
        super().__init__()
        channels = tuple(int(value) for value in channels)
        if len(channels) < 2:
            raise ValueError("OceanUNet requires at least two channel levels")
        if any(value < 1 for value in channels):
            raise ValueError(f"All channel levels must be positive: {channels}")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.channels = channels
        self.stem = DoubleConv(
            self.in_channels,
            channels[0],
            normalization,
            group_count,
            float(dropout),
        )
        self.down_blocks = nn.ModuleList(
            Down(
                channels[index - 1],
                channels[index],
                normalization,
                group_count,
                float(dropout),
            )
            for index in range(1, len(channels))
        )
        self.up_blocks = nn.ModuleList(
            Up(
                channels[index],
                channels[index - 1],
                channels[index - 1],
                normalization,
                group_count,
                float(dropout),
                bilinear,
            )
            for index in range(len(channels) - 1, 0, -1)
        )
        self.output = nn.Conv2d(channels[0], self.out_channels, kernel_size=1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"OceanUNet expects [B,C,H,W], received {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"OceanUNet received {x.shape[1]} channels, expected {self.in_channels}"
            )
        features = [self.stem(x)]
        for down in self.down_blocks:
            features.append(down(features[-1]))
        x = features[-1]
        for up, skip in zip(self.up_blocks, reversed(features[:-1])):
            x = up(x, skip)
        return self.output(x)


def build_ocean_unet(cfg: Dict[str, Any]) -> OceanUNet:
    data_cfg = cfg["data"]
    task_cfg = cfg["task"]
    model_cfg = cfg["model"]
    mode = str(task_cfg["mode"])
    history_frames = int(data_cfg.get("history_frames", 8))
    if mode == "direct":
        in_channels = history_frames
    elif mode == "ts_conversion":
        in_channels = history_frames - 1
    else:
        raise ValueError(f"Unsupported task mode: {mode!r}")
    return OceanUNet(
        in_channels=in_channels,
        out_channels=int(data_cfg.get("pred_len", 7)),
        channels=model_cfg.get("channels", [16, 32, 64, 128, 256]),
        normalization=str(model_cfg.get("normalization", "batch")),
        group_count=int(model_cfg.get("group_count", 8)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        bilinear=bool(model_cfg.get("bilinear", True)),
    )


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

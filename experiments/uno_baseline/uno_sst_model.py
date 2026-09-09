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


def _mode_pair_list(values: Sequence[Sequence[int]] | Sequence[int], levels: int) -> List[Tuple[int, int]]:
    if not values:
        return [(12, 16) for _ in range(levels)]
    if isinstance(values[0], int):
        out = [_pair(values)]  # type: ignore[arg-type]
    else:
        out = [_pair(v) for v in values]  # type: ignore[arg-type]
    while len(out) < levels:
        out.append(out[-1])
    return out[:levels]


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


class SpectralConv2d(nn.Module):
    """2D Fourier integral layer with optional output-domain resizing."""

    def __init__(self, in_channels: int, out_channels: int, modes: Tuple[int, int]) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes_h = int(modes[0])
        self.modes_w = int(modes[1])
        scale = 1.0 / max(1, in_channels * out_channels)
        shape = (in_channels, out_channels, self.modes_h, self.modes_w, 2)
        self.weight_pos = nn.Parameter(scale * torch.randn(*shape))
        self.weight_neg = nn.Parameter(scale * torch.randn(*shape))

    @staticmethod
    def _compl_mul2d(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        weight_c = torch.view_as_complex(weight.float())
        return torch.einsum("bihw,iohw->bohw", x, weight_c)

    def forward(self, x: torch.Tensor, output_size: Tuple[int, int] | None = None) -> torch.Tensor:
        batch, _, height, width = x.shape
        out_h, out_w = output_size or (height, width)
        x_ft = torch.fft.rfft2(x.float(), dim=(-2, -1), norm="ortho")
        out_ft = torch.zeros(
            batch,
            self.out_channels,
            out_h,
            out_w // 2 + 1,
            device=x.device,
            dtype=torch.cfloat,
        )

        modes_h = min(self.modes_h, height // 2, out_h // 2)
        modes_w = min(self.modes_w, width // 2 + 1, out_w // 2 + 1)
        if modes_h > 0 and modes_w > 0:
            out_ft[:, :, :modes_h, :modes_w] = self._compl_mul2d(
                x_ft[:, :, :modes_h, :modes_w],
                self.weight_pos[:, :, :modes_h, :modes_w],
            )
            out_ft[:, :, -modes_h:, :modes_w] = self._compl_mul2d(
                x_ft[:, :, -modes_h:, :modes_w],
                self.weight_neg[:, :, :modes_h, :modes_w],
            )
        y = torch.fft.irfft2(out_ft, s=(out_h, out_w), dim=(-2, -1), norm="ortho")
        return y.to(dtype=x.dtype)


class UNOBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes: Tuple[int, int],
        groups: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(in_channels, out_channels, modes)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.norm = nn.GroupNorm(_valid_groups(out_channels, groups), out_channels)
        self.local = ConvNormAct(out_channels, out_channels, groups=groups, dropout=dropout)

    def forward(self, x: torch.Tensor, output_size: Tuple[int, int] | None = None) -> torch.Tensor:
        if output_size is None:
            output_size = x.shape[-2:]
        point = x
        if point.shape[-2:] != output_size:
            point = F.interpolate(point, size=output_size, mode="bilinear", align_corners=False)
        y = self.spectral(x, output_size=output_size) + self.pointwise(point)
        y = F.gelu(self.norm(y))
        return self.local(y) + y


class UNOStepOperator(nn.Module):
    """One-step U-shaped neural operator from history window to SST residual."""

    def __init__(
        self,
        in_channels: int,
        input_len: int,
        width: int,
        modes: Sequence[Tuple[int, int]],
        groups: int,
        dropout: float,
        bottleneck_depth: int,
        use_coord_channels: bool,
    ) -> None:
        super().__init__()
        self.input_len = int(input_len)
        self.use_coord_channels = bool(use_coord_channels)
        lifted_in = in_channels * input_len + (2 if self.use_coord_channels else 0)
        c0, c1, c2 = int(width), int(width * 2), int(width * 4)
        self.lift = nn.Sequential(
            nn.Conv2d(lifted_in, c0, kernel_size=1),
            nn.GroupNorm(_valid_groups(c0, groups), c0),
            nn.GELU(),
        )
        self.enc0 = UNOBlock(c0, c0, modes[0], groups=groups, dropout=dropout)
        self.enc1 = UNOBlock(c0, c1, modes[1], groups=groups, dropout=dropout)
        self.enc2 = UNOBlock(c1, c2, modes[2], groups=groups, dropout=dropout)
        self.bottleneck = nn.ModuleList(
            UNOBlock(c2, c2, modes[2], groups=groups, dropout=dropout) for _ in range(max(int(bottleneck_depth), 1))
        )
        self.dec1 = UNOBlock(c2 + c1, c1, modes[1], groups=groups, dropout=dropout)
        self.dec0 = UNOBlock(c1 + c0, c0, modes[0], groups=groups, dropout=dropout)
        self.refine = UNOBlock(c0, c0, modes[0], groups=groups, dropout=dropout)
        self.head = nn.Sequential(
            ConvNormAct(c0, c0, groups=groups, dropout=dropout),
            nn.Conv2d(c0, 1, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].bias)
        nn.init.trunc_normal_(self.head[-1].weight, std=1e-3)

    @staticmethod
    def _coord_channels(batch: int, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        lat = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
        lon = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
        yy = lat[None, None, :, None].expand(batch, 1, height, width)
        xx = lon[None, None, None, :].expand(batch, 1, height, width)
        return torch.cat([yy, xx], dim=1)

    @staticmethod
    def _half_size(size: Tuple[int, int]) -> Tuple[int, int]:
        return max(2, (size[0] + 1) // 2), max(2, (size[1] + 1) // 2)

    def forward(self, window: torch.Tensor) -> torch.Tensor:
        batch, time, channels, height, width = window.shape
        if time != self.input_len:
            raise ValueError(f"Expected history window length {self.input_len}, got {time}.")
        y = window.reshape(batch, time * channels, height, width)
        if self.use_coord_channels:
            y = torch.cat([y, self._coord_channels(batch, height, width, y.device, y.dtype)], dim=1)

        full_size = (height, width)
        half_size = self._half_size(full_size)
        quarter_size = self._half_size(half_size)

        e0 = self.enc0(self.lift(y), output_size=full_size)
        e1 = self.enc1(e0, output_size=half_size)
        e2 = self.enc2(e1, output_size=quarter_size)
        z = e2
        for block in self.bottleneck:
            z = block(z, output_size=quarter_size)
        z = F.interpolate(z, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        z = self.dec1(torch.cat([z, e1], dim=1), output_size=e1.shape[-2:])
        z = F.interpolate(z, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        z = self.dec0(torch.cat([z, e0], dim=1), output_size=full_size)
        z = self.refine(z, output_size=full_size)
        return self.head(z)


class UNOSSTAutoregressiveModel(nn.Module):
    """Pure-SST U-NO-lite baseline with explicit one-day recurrent rollout."""

    def __init__(self, cfg: Dict, channel_names: List[str]) -> None:
        super().__init__()
        data_cfg = cfg["data"]
        model_cfg = cfg.get("model", {})
        uno_cfg = model_cfg.get("uno", model_cfg.get("uno_lite", {}))

        self.channel_names = list(channel_names)
        if self.channel_names != ["sst"]:
            raise ValueError(f"UNOSSTAutoregressiveModel is a pure SST baseline; got channels={self.channel_names}.")
        self.input_len = int(data_cfg["input_len"])
        self.pred_len = int(data_cfg["pred_len"])
        self.prediction_mode = str(model_cfg.get("prediction_mode", "residual")).lower()
        if self.prediction_mode != "residual":
            raise ValueError("U-NO autoregressive baseline currently expects prediction_mode=residual.")
        self.detach_feedback = bool(uno_cfg.get("detach_feedback", False))

        runtime = cfg.get("_runtime", {})
        means = runtime.get("channel_stats_mean")
        stds = runtime.get("channel_stats_std")
        if means is None or stds is None:
            raise ValueError(
                "U-NO autoregressive feedback needs runtime channel stats. "
                "Use scripts/train.py, scripts/test.py, or scripts/diagnose.py after the stats injection patch."
            )
        self.register_buffer("sst_mean", torch.tensor(float(means[0]), dtype=torch.float32), persistent=False)
        self.register_buffer("sst_std", torch.tensor(max(float(stds[0]), 1e-6), dtype=torch.float32), persistent=False)

        width = int(uno_cfg.get("width", 32))
        modes = _mode_pair_list(uno_cfg.get("modes", [[16, 20], [12, 16], [8, 12]]), levels=3)
        groups = int(uno_cfg.get("groups", 8))
        dropout = float(uno_cfg.get("dropout", 0.05))
        bottleneck_depth = int(uno_cfg.get("bottleneck_depth", 2))
        use_coord_channels = bool(uno_cfg.get("use_coord_channels", True))
        self.step_operator = UNOStepOperator(
            in_channels=len(self.channel_names),
            input_len=self.input_len,
            width=width,
            modes=modes,
            groups=groups,
            dropout=dropout,
            bottleneck_depth=bottleneck_depth,
            use_coord_channels=use_coord_channels,
        )

    def _normalize_sst(self, sst: torch.Tensor) -> torch.Tensor:
        return (sst - self.sst_mean.to(dtype=sst.dtype)) / self.sst_std.to(dtype=sst.dtype)

    def _denormalize_sst(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sst_std.to(dtype=x.dtype) + self.sst_mean.to(dtype=x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        last_sst: torch.Tensor | None = None,
        return_components: bool = False,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        batch, time, channels, height, width = x.shape
        if time != self.input_len or channels != 1:
            raise ValueError(f"Expected input shape [B,{self.input_len},1,H,W], got {list(x.shape)}.")

        if last_sst is None:
            current = self._denormalize_sst(x[:, -1, :1])
        else:
            current = last_sst[:, None] if last_sst.ndim == 3 else last_sst
        if current.ndim != 4:
            raise ValueError(f"Expected last_sst shape [B,1,H,W] or [B,H,W], got {list(current.shape)}.")

        window = x
        preds = []
        deltas = []
        for _ in range(self.pred_len):
            delta = self.step_operator(window)
            current = current + delta
            preds.append(current)
            deltas.append(delta)
            feedback = self._normalize_sst(current)
            if self.detach_feedback:
                feedback = feedback.detach()
            window = torch.cat([window[:, 1:], feedback[:, None]], dim=1)

        pred = torch.stack(preds, dim=1)
        delta_seq = torch.stack(deltas, dim=1)
        if return_components:
            return {"pred": pred, "uno_delta": delta_seq}
        return pred

from __future__ import annotations

from collections import OrderedDict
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


def _pair(values: Sequence[int] | int) -> Tuple[int, int]:
    if isinstance(values, int):
        return int(values), int(values)
    if len(values) != 2:
        raise ValueError(f"Expected a 2-value kernel size, got {values}.")
    return int(values[0]), int(values[1])


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.GroupNorm(_valid_groups(out_channels, groups), out_channels),
            nn.SiLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(float(dropout)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, groups: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvNormAct(channels, channels, kernel_size=3, groups=groups, dropout=dropout),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(channels, groups), channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class FrameEncoder(nn.Module):
    """Shared spatial encoder applied to every observed SST anomaly frame."""

    def __init__(self, in_channels: int, channels: Sequence[int], groups: int, dropout: float) -> None:
        super().__init__()
        if len(channels) < 2:
            raise ValueError(f"latent_convgru.encoder_channels must contain at least 2 values, got {channels}.")
        channels = [int(c) for c in channels]
        self.stem = nn.Sequential(
            ConvNormAct(in_channels, channels[0], kernel_size=3, groups=groups, dropout=dropout),
            ResidualConvBlock(channels[0], groups=groups, dropout=dropout),
        )
        downs: List[nn.Module] = []
        for in_ch, out_ch in zip(channels[:-1], channels[1:]):
            downs.append(
                nn.Sequential(
                    ConvNormAct(in_ch, out_ch, kernel_size=3, stride=2, groups=groups, dropout=dropout),
                    ResidualConvBlock(out_ch, groups=groups, dropout=dropout),
                )
            )
        self.downs = nn.ModuleList(downs)

    def forward(self, x: torch.Tensor) -> tuple[List[torch.Tensor], torch.Tensor]:
        y = self.stem(x)
        skips = [y]
        for idx, down in enumerate(self.downs):
            y = down(y)
            if idx < len(self.downs) - 1:
                skips.append(y)
        return skips, y


class ConvGRUCell(nn.Module):
    """A compact ConvGRU cell for latent autoregressive rollout."""

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int | Sequence[int] = 3) -> None:
        super().__init__()
        kh, kw = _pair(kernel_size)
        padding = (kh // 2, kw // 2)
        self.hidden_channels = int(hidden_channels)
        self.gates = nn.Conv2d(in_channels + hidden_channels, 2 * hidden_channels, kernel_size=(kh, kw), padding=padding)
        self.candidate = nn.Conv2d(in_channels + hidden_channels, hidden_channels, kernel_size=(kh, kw), padding=padding)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None) -> torch.Tensor:
        if h is None:
            h = x.new_zeros((x.shape[0], self.hidden_channels, x.shape[-2], x.shape[-1]))
        hx = torch.cat([x, h], dim=1)
        reset, update = torch.chunk(torch.sigmoid(self.gates(hx)), 2, dim=1)
        candidate = torch.tanh(self.candidate(torch.cat([x, reset * h], dim=1)))
        return (1.0 - update) * h + update * candidate


class LatentDecoder(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        skip_channels: Sequence[int],
        out_channels: int,
        groups: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        current_channels = int(hidden_channels)
        for skip_ch in reversed([int(c) for c in skip_channels]):
            self.blocks.append(
                nn.Sequential(
                    ConvNormAct(current_channels + skip_ch, skip_ch, kernel_size=3, groups=groups, dropout=dropout),
                    ResidualConvBlock(skip_ch, groups=groups, dropout=dropout),
                )
            )
            current_channels = skip_ch
        self.readout = nn.Conv2d(current_channels, out_channels, kernel_size=1)

    def forward(
        self,
        latent: torch.Tensor,
        skips: Sequence[torch.Tensor],
        output_size: Tuple[int, int],
    ) -> torch.Tensor:
        y = latent
        for block, skip in zip(self.blocks, reversed(list(skips))):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = block(torch.cat([y, skip], dim=1))
        y = self.readout(y)
        if y.shape[-2:] != output_size:
            y = F.interpolate(y, size=output_size, mode="bilinear", align_corners=False)
        return y


class LatentConvGRUSSTModel(nn.Module):
    """Low-resolution latent recurrent baseline for SST anomaly forecasting.

    The model keeps the strong spatial prior of a CNN encoder/decoder, but the
    future trajectory is generated by explicit ConvGRU rollout in the bottleneck.
    This isolates the question of whether lead-day 5-7 errors come from missing
    future-state propagation in the previous parallel decoders.
    """

    def __init__(self, cfg: Dict, channel_names: List[str]) -> None:
        super().__init__()
        data_cfg = cfg["data"]
        model_cfg = cfg.get("model", {})
        recurrent_cfg = model_cfg.get("latent_convgru", {})

        self.channel_names = list(channel_names)
        self.input_len = int(data_cfg["input_len"])
        self.pred_len = int(data_cfg["pred_len"])
        self.out_channels = int(recurrent_cfg.get("out_channels", 1))
        self.prediction_mode = str(model_cfg.get("prediction_mode", "residual")).lower()
        if self.prediction_mode not in {"direct", "residual"}:
            raise ValueError(f"latent_convgru supports prediction_mode direct/residual, got {self.prediction_mode}.")
        if self.out_channels != 1:
            raise ValueError("Current SST diagnostics expect latent_convgru.out_channels=1.")

        in_channels = len(channel_names)
        encoder_channels = recurrent_cfg.get("encoder_channels", [32, 64, 128])
        hidden_channels = int(recurrent_cfg.get("hidden_channels", encoder_channels[-1]))
        num_layers = int(recurrent_cfg.get("num_layers", 2))
        if num_layers < 1:
            raise ValueError("latent_convgru.num_layers must be >= 1.")
        groups = int(recurrent_cfg.get("groups", 8))
        dropout = float(recurrent_cfg.get("dropout", 0.0))
        kernel_size = recurrent_cfg.get("kernel_size", 3)

        self.encoder = FrameEncoder(in_channels, encoder_channels, groups=groups, dropout=dropout)
        latent_channels = int(encoder_channels[-1])
        cells: List[nn.Module] = []
        for layer_idx in range(num_layers):
            cell_in = latent_channels if layer_idx == 0 else hidden_channels
            cells.append(ConvGRUCell(cell_in, hidden_channels, kernel_size=kernel_size))
        self.cells = nn.ModuleList(cells)
        self.feedback = nn.Sequential(
            nn.Conv2d(hidden_channels, latent_channels, kernel_size=1),
            nn.GroupNorm(_valid_groups(latent_channels, groups), latent_channels),
            nn.SiLU(inplace=True),
        )
        self.decoder = LatentDecoder(
            hidden_channels=hidden_channels,
            skip_channels=encoder_channels[:-1],
            out_channels=self.out_channels,
            groups=groups,
            dropout=dropout,
        )

    @staticmethod
    def _migrate_legacy_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Map pre-81x121 ConvGRU checkpoint keys to the generalized module names."""
        legacy_prefixes = (
            "encoder.down1.",
            "encoder.down2.",
            "decoder.to_e1.",
            "decoder.refine_e1.",
            "decoder.to_e0.",
            "decoder.refine_e0.",
        )
        if not any(any(key.startswith(prefix) for prefix in legacy_prefixes) for key in state_dict):
            return state_dict

        migrated = OrderedDict()
        replacements = (
            ("encoder.down1.", "encoder.downs.0."),
            ("encoder.down2.", "encoder.downs.1."),
            ("decoder.to_e1.", "decoder.blocks.0.0."),
            ("decoder.refine_e1.", "decoder.blocks.0.1."),
            ("decoder.to_e0.", "decoder.blocks.1.0."),
            ("decoder.refine_e0.", "decoder.blocks.1.1."),
        )
        for key, value in state_dict.items():
            new_key = key
            for old, new in replacements:
                if new_key.startswith(old):
                    new_key = new + new_key[len(old) :]
                    break
            migrated[new_key] = value
        return migrated

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        state_dict = self._migrate_legacy_state_dict(state_dict)
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        except TypeError:
            return super().load_state_dict(state_dict, strict=strict)

    def _encode_sequence(self, x: torch.Tensor) -> tuple[torch.Tensor, List[torch.Tensor]]:
        batch, time, channels, height, width = x.shape
        if time != self.input_len:
            raise ValueError(f"Expected input_len={self.input_len}, got {time}.")
        flat = x.reshape(batch * time, channels, height, width)
        skip_flats, latent_flat = self.encoder(flat)
        latent = latent_flat.reshape(batch, time, latent_flat.shape[1], latent_flat.shape[2], latent_flat.shape[3])
        last_skips = [
            skip.reshape(batch, time, skip.shape[1], skip.shape[2], skip.shape[3])[:, -1]
            for skip in skip_flats
        ]
        return latent, last_skips

    def _advance_cells(self, x: torch.Tensor, states: List[torch.Tensor | None]) -> List[torch.Tensor]:
        next_states: List[torch.Tensor] = []
        layer_input = x
        for idx, cell in enumerate(self.cells):
            h = cell(layer_input, states[idx])
            next_states.append(h)
            layer_input = h
        return next_states

    def forward(
        self,
        x: torch.Tensor,
        last_sst: torch.Tensor | None = None,
        return_components: bool = False,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        batch, _, _, height, width = x.shape
        latent_seq, skips = self._encode_sequence(x)
        states: List[torch.Tensor | None] = [None for _ in self.cells]

        for step in range(self.input_len):
            states = self._advance_cells(latent_seq[:, step], states)

        future_input = latent_seq[:, -1]
        deltas = []
        for _ in range(self.pred_len):
            states = self._advance_cells(future_input, states)
            top_state = states[-1]
            delta = self.decoder(top_state, skips, output_size=(height, width))
            deltas.append(delta)
            future_input = self.feedback(top_state)
        delta_seq = torch.stack(deltas, dim=1)

        if self.prediction_mode == "residual":
            if last_sst is None:
                last_sst = x[:, -1, :1]
            if last_sst.ndim == 3:
                last_sst = last_sst[:, None]
            pred = last_sst[:, None] + delta_seq
        else:
            pred = delta_seq

        if return_components:
            return {"pred": pred, "latent_recurrent_delta": delta_seq}
        return pred

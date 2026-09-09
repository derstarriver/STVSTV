from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .latent_convgru_model import ConvNormAct, ResidualConvBlock, _pair, _valid_groups


class MultiScaleFrameEncoder(nn.Module):
    """Shared CNN encoder that keeps last-frame skips and emits a low-res latent."""

    def __init__(self, in_channels: int, channels: Sequence[int], groups: int, dropout: float) -> None:
        super().__init__()
        if len(channels) < 3:
            raise ValueError(f"latent_stlstm.encoder_channels must contain at least 3 values, got {channels}.")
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


class MultiScaleLatentDecoder(nn.Module):
    """Decode recurrent latent states with last-observed-frame spatial skips."""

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

    def forward(self, latent: torch.Tensor, skips: Sequence[torch.Tensor], output_size: Tuple[int, int]) -> torch.Tensor:
        y = latent
        for block, skip in zip(self.blocks, reversed(list(skips))):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = block(torch.cat([y, skip], dim=1))
        y = self.readout(y)
        if y.shape[-2:] != output_size:
            y = F.interpolate(y, size=output_size, mode="bilinear", align_corners=False)
        return y


class SpatioTemporalLSTMCell(nn.Module):
    """PredRNN-style ST-LSTM cell with temporal memory C and shared memory M."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        kernel_size: int | Sequence[int] = 3,
        forget_bias: float = 1.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        kh, kw = _pair(kernel_size)
        padding = (kh // 2, kw // 2)
        self.hidden_channels = int(hidden_channels)
        self.forget_bias = float(forget_bias)
        self.x_proj = nn.Conv2d(in_channels, 7 * hidden_channels, kernel_size=(kh, kw), padding=padding)
        self.h_proj = nn.Conv2d(hidden_channels, 4 * hidden_channels, kernel_size=(kh, kw), padding=padding)
        self.m_proj = nn.Conv2d(hidden_channels, 4 * hidden_channels, kernel_size=(kh, kw), padding=padding)
        self.memory_proj = nn.Conv2d(2 * hidden_channels, hidden_channels, kernel_size=1)
        self.output_proj = nn.Conv2d(2 * hidden_channels, hidden_channels, kernel_size=1)
        self.dropout = nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity()

    def _zero_state(self, x: torch.Tensor) -> torch.Tensor:
        return x.new_zeros((x.shape[0], self.hidden_channels, x.shape[-2], x.shape[-1]))

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor | None,
        c: torch.Tensor | None,
        memory: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if h is None:
            h = self._zero_state(x)
        if c is None:
            c = self._zero_state(x)
        if memory is None:
            memory = self._zero_state(x)

        x_i, x_f, x_g, x_i_m, x_f_m, x_g_m, x_o = torch.chunk(self.x_proj(x), 7, dim=1)
        h_i, h_f, h_g, h_o = torch.chunk(self.h_proj(h), 4, dim=1)
        m_i, m_f, m_g, m_o = torch.chunk(self.m_proj(memory), 4, dim=1)

        i = torch.sigmoid(x_i + h_i)
        f = torch.sigmoid(x_f + h_f + self.forget_bias)
        g = torch.tanh(x_g + h_g)
        c_next = f * c + i * g

        i_m = torch.sigmoid(x_i_m + m_i)
        f_m = torch.sigmoid(x_f_m + m_f + self.forget_bias)
        g_m = torch.tanh(x_g_m + m_g)
        memory_next = f_m * memory + i_m * g_m

        memory_pair = torch.cat([c_next, memory_next], dim=1)
        output_gate = torch.sigmoid(x_o + h_o + m_o + self.output_proj(memory_pair))
        h_next = output_gate * torch.tanh(self.memory_proj(memory_pair))
        h_next = self.dropout(h_next)
        return h_next, c_next, memory_next


class LatentSTLSTMSSTModel(nn.Module):
    """Low-resolution PredRNN-lite baseline for SST anomaly forecasting.

    Compared with the ConvGRU baseline, each recurrent layer keeps a temporal
    cell memory C while a shared spatiotemporal memory M flows through layers.
    This is the Step-2 test before adding memory-decoupling loss.
    """

    def __init__(self, cfg: Dict, channel_names: List[str]) -> None:
        super().__init__()
        data_cfg = cfg["data"]
        model_cfg = cfg.get("model", {})
        recurrent_cfg = model_cfg.get("latent_stlstm", model_cfg.get("predrnn_lite", {}))

        self.channel_names = list(channel_names)
        self.input_len = int(data_cfg["input_len"])
        self.pred_len = int(data_cfg["pred_len"])
        self.out_channels = int(recurrent_cfg.get("out_channels", 1))
        self.prediction_mode = str(model_cfg.get("prediction_mode", "residual")).lower()
        if self.prediction_mode not in {"direct", "residual"}:
            raise ValueError(f"latent_stlstm supports prediction_mode direct/residual, got {self.prediction_mode}.")
        if self.out_channels != 1:
            raise ValueError("Current SST diagnostics expect latent_stlstm.out_channels=1.")

        in_channels = len(channel_names)
        encoder_channels = [int(c) for c in recurrent_cfg.get("encoder_channels", [24, 48, 96, 128])]
        hidden_channels = int(recurrent_cfg.get("hidden_channels", encoder_channels[-1]))
        num_layers = int(recurrent_cfg.get("num_layers", 2))
        if num_layers < 1:
            raise ValueError("latent_stlstm.num_layers must be >= 1.")
        groups = int(recurrent_cfg.get("groups", 8))
        dropout = float(recurrent_cfg.get("dropout", 0.0))
        cell_dropout = float(recurrent_cfg.get("cell_dropout", 0.0))
        kernel_size = recurrent_cfg.get("kernel_size", 3)
        forget_bias = float(recurrent_cfg.get("forget_bias", 1.0))

        self.encoder = MultiScaleFrameEncoder(in_channels, encoder_channels, groups=groups, dropout=dropout)
        latent_channels = int(encoder_channels[-1])
        cells: List[nn.Module] = []
        for layer_idx in range(num_layers):
            cell_in = latent_channels if layer_idx == 0 else hidden_channels
            cells.append(
                SpatioTemporalLSTMCell(
                    cell_in,
                    hidden_channels,
                    kernel_size=kernel_size,
                    forget_bias=forget_bias,
                    dropout=cell_dropout,
                )
            )
        self.cells = nn.ModuleList(cells)
        self.feedback = nn.Sequential(
            nn.Conv2d(hidden_channels, latent_channels, kernel_size=1),
            nn.GroupNorm(_valid_groups(latent_channels, groups), latent_channels),
            nn.SiLU(inplace=True),
        )
        self.decoder = MultiScaleLatentDecoder(
            hidden_channels=hidden_channels,
            skip_channels=encoder_channels[:-1],
            out_channels=self.out_channels,
            groups=groups,
            dropout=dropout,
        )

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

    def _advance_cells(
        self,
        x: torch.Tensor,
        h_states: List[torch.Tensor | None],
        c_states: List[torch.Tensor | None],
        memory: torch.Tensor | None,
    ) -> tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
        next_h: List[torch.Tensor] = []
        next_c: List[torch.Tensor] = []
        layer_input = x
        for idx, cell in enumerate(self.cells):
            h, c, memory = cell(layer_input, h_states[idx], c_states[idx], memory)
            next_h.append(h)
            next_c.append(c)
            layer_input = h
        if memory is None:
            raise RuntimeError("ST-LSTM memory should be initialized after at least one cell update.")
        return next_h, next_c, memory

    def forward(
        self,
        x: torch.Tensor,
        last_sst: torch.Tensor | None = None,
        return_components: bool = False,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        _, _, _, height, width = x.shape
        latent_seq, skips = self._encode_sequence(x)
        h_states: List[torch.Tensor | None] = [None for _ in self.cells]
        c_states: List[torch.Tensor | None] = [None for _ in self.cells]
        memory: torch.Tensor | None = None

        for step in range(self.input_len):
            h_states, c_states, memory = self._advance_cells(latent_seq[:, step], h_states, c_states, memory)

        future_input = latent_seq[:, -1]
        deltas = []
        for _ in range(self.pred_len):
            h_states, c_states, memory = self._advance_cells(future_input, h_states, c_states, memory)
            top_state = h_states[-1]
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
            return {"pred": pred, "latent_stlstm_delta": delta_seq}
        return pred

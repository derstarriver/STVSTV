from __future__ import annotations

from typing import Dict, List

from torch import nn

from .model import STVDynamicsModel
from .unet_model import STVUNetDynamicsModel


def build_model(cfg: Dict, channel_names: List[str]) -> nn.Module:
    backbone_type = str(cfg["model"].get("backbone_type", "transformer")).lower()
    if backbone_type in {"transformer", "factorized_transformer", "stv"}:
        return STVDynamicsModel(cfg, channel_names)
    if backbone_type in {"temporal_unet", "unet", "ms_temporal_unet"}:
        return STVUNetDynamicsModel(cfg, channel_names)
    raise ValueError(f"Unsupported model.backbone_type: {backbone_type}")

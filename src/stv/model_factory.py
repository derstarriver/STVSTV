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
    if backbone_type in {"simvp", "simvp_sst", "simvp_incepu"}:
        from experiments.simvp_baseline.simvp_sst_model import SimVPSSTAnomalyModel

        return SimVPSSTAnomalyModel(cfg, channel_names)
    if backbone_type in {"earthformer_light"}:
        from experiments.earthformer_baseline.earthformer_light_model import EarthFormerLightSSTModel

        return EarthFormerLightSSTModel(cfg, channel_names)
    if backbone_type in {"earthformer", "earthformer_stv", "cuboid_transformer", "cuboid_transformer_stv"}:
        from experiments.earthformer_baseline.earthformer_stv_model import EarthFormerSTVModel

        return EarthFormerSTVModel(cfg, channel_names)
    if backbone_type in {"sst_afno", "afno_sst", "fourcastnet_sst"}:
        from experiments.afno_baseline.afno_sst_model import SSTAFNOForecastModel

        return SSTAFNOForecastModel(cfg, channel_names)
    if backbone_type in {"uno_lite", "uno_sst", "uno_autoregressive", "uno_ar_sst"}:
        from experiments.uno_baseline.uno_sst_model import UNOSSTAutoregressiveModel

        return UNOSSTAutoregressiveModel(cfg, channel_names)
    if backbone_type in {"sstformer_cascade", "sstformer_lite", "sstformer_sst"}:
        from experiments.sstformer_baseline.sstformer_cascade_model import SSTFormerCascadeModel

        return SSTFormerCascadeModel(cfg, channel_names)
    if backbone_type in {"lead_specialist_unet", "lead_specialist_sst", "lead_range_specialist"}:
        from experiments.lead_specialist_baseline.lead_specialist_sst_model import LeadSpecialistSSTModel

        return LeadSpecialistSSTModel(cfg, channel_names)
    if backbone_type in {"amp_lead_head_sst", "amplitude_lead_head_sst", "amp_mechanism_sst"}:
        from experiments.amp_mechanism.amp_lead_head_sst_model import AmpLeadHeadSSTModel

        return AmpLeadHeadSSTModel(cfg, channel_names)
    if backbone_type in {"latent_convgru", "latent_recurrent", "latent_convgru_sst"}:
        from experiments.latent_recurrent_baseline.latent_convgru_model import LatentConvGRUSSTModel

        return LatentConvGRUSSTModel(cfg, channel_names)
    if backbone_type in {"latent_stlstm", "predrnn_lite", "latent_predrnn"}:
        from experiments.latent_recurrent_baseline.latent_stlstm_model import LatentSTLSTMSSTModel

        return LatentSTLSTMSSTModel(cfg, channel_names)
    raise ValueError(f"Unsupported model.backbone_type: {backbone_type}")

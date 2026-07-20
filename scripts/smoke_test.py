import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.model_factory import build_model
from src.stv.utils import load_config


def main() -> None:
    cfg = load_config(str(ROOT / "configs" / "stvformer_dynamics.yaml"))
    channel_names = ["sst", "u10", "v10", "sla"]
    x = torch.randn(2, cfg["data"]["input_len"], len(channel_names), 32, 48)
    last_sst = torch.randn(2, 1, 32, 48)

    for mode, use_dynamics, residual_source, decoder_enabled, lead_enabled, skip_enabled in [
        ("direct", False, "sst", False, False, False),
        ("residual", False, "sst", False, False, False),
        ("residual", False, "all", False, False, False),
        ("gated_residual", True, "sst", False, False, False),
        ("signed_gated_residual", True, "sst", False, False, False),
        ("signed_gated_residual", True, "sst", True, False, False),
        ("signed_gated_residual", True, "sst", True, True, False),
        ("signed_gated_residual", True, "sst", True, False, True),
    ]:
        cfg["model"]["prediction_mode"] = mode
        cfg["model"]["use_dynamics"] = use_dynamics
        cfg["model"]["residual_source"] = residual_source
        cfg["model"]["decoder"] = {"enabled": decoder_enabled, "hidden_dim": 32, "stages": 3, "skip_enabled": skip_enabled, "skip_dim": 8}
        cfg["model"]["lead_time"] = {"enabled": lead_enabled}
        cfg["model"].pop("backbone_type", None)
        model = build_model(cfg, channel_names)
        y = model(x, last_sst=last_sst)
        suffix = "decoder_skip" if decoder_enabled and skip_enabled else ("decoder_lead" if decoder_enabled and lead_enabled else ("decoder" if decoder_enabled else "plain"))
        print(f"{mode}/{residual_source}/{suffix} input :", tuple(x.shape))
        print(f"{mode}/{residual_source}/{suffix} output:", tuple(y.shape))
        assert y.shape == (2, cfg["data"]["pred_len"], 1, 32, 48)

    cfg = load_config(str(ROOT / "configs" / "stvformer_dynamics.yaml"))
    cfg["model"]["backbone_type"] = "temporal_unet"
    cfg["model"]["prediction_mode"] = "signed_gated_residual"
    cfg["model"]["use_dynamics"] = True
    cfg["model"]["unet"] = {
        "base_dim": 8,
        "dropout": 0.0,
        "temporal_modes": ["mean_last", "mean_last", "mean_last"],
    }
    unet = build_model(cfg, channel_names)
    out = unet(x, last_sst=last_sst, return_components=True)
    y = out["pred"]
    print("temporal_unet/signed_gated_residual input :", tuple(x.shape))
    print("temporal_unet/signed_gated_residual output:", tuple(y.shape))
    assert y.shape == (2, cfg["data"]["pred_len"], 1, 32, 48)
    for key in ("base_delta", "odam_contribution", "warm_gate", "cool_gate"):
        assert key in out


if __name__ == "__main__":
    main()

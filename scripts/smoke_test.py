import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.model import STVDynamicsModel
from src.stv.utils import load_config


def main() -> None:
    cfg = load_config(str(ROOT / "configs" / "stvformer_dynamics.yaml"))
    channel_names = ["sst", "u10", "v10", "sla"]
    x = torch.randn(2, cfg["data"]["input_len"], len(channel_names), 32, 48)
    last_sst = torch.randn(2, 1, 32, 48)

    for mode, use_dynamics, residual_source, decoder_enabled, lead_enabled in [
        ("direct", False, "sst", False, False),
        ("residual", False, "sst", False, False),
        ("residual", False, "all", False, False),
        ("gated_residual", True, "sst", False, False),
        ("signed_gated_residual", True, "sst", False, False),
        ("signed_gated_residual", True, "sst", True, False),
        ("signed_gated_residual", True, "sst", True, True),
    ]:
        cfg["model"]["prediction_mode"] = mode
        cfg["model"]["use_dynamics"] = use_dynamics
        cfg["model"]["residual_source"] = residual_source
        cfg["model"]["decoder"] = {"enabled": decoder_enabled, "hidden_dim": 32, "stages": 3}
        cfg["model"]["lead_time"] = {"enabled": lead_enabled}
        model = STVDynamicsModel(cfg, channel_names)
        y = model(x, last_sst=last_sst)
        suffix = "decoder_lead" if decoder_enabled and lead_enabled else ("decoder" if decoder_enabled else "plain")
        print(f"{mode}/{residual_source}/{suffix} input :", tuple(x.shape))
        print(f"{mode}/{residual_source}/{suffix} output:", tuple(y.shape))
        assert y.shape == (2, cfg["data"]["pred_len"], 1, 32, 48)


if __name__ == "__main__":
    main()

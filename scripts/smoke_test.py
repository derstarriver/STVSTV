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

    for mode, use_dynamics, residual_source in [
        ("direct", False, "sst"),
        ("residual", False, "sst"),
        ("residual", False, "all"),
        ("gated_residual", True, "sst"),
        ("signed_gated_residual", True, "sst"),
    ]:
        cfg["model"]["prediction_mode"] = mode
        cfg["model"]["use_dynamics"] = use_dynamics
        cfg["model"]["residual_source"] = residual_source
        model = STVDynamicsModel(cfg, channel_names)
        y = model(x, last_sst=last_sst)
        print(f"{mode}/{residual_source} input :", tuple(x.shape))
        print(f"{mode}/{residual_source} output:", tuple(y.shape))
        assert y.shape == (2, cfg["data"]["pred_len"], 1, 32, 48)


if __name__ == "__main__":
    main()

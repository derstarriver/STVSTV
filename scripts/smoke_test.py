import sys
from pathlib import Path

import torch
#简单测试模型能否跑通
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.model import STVDynamicsModel
from src.stv.utils import load_config


def main() -> None:
    cfg = load_config(str(ROOT / "configs" / "stvformer_dynamics.yaml"))
    channel_names = ["sst", "u10", "v10", "sla"]
    model = STVDynamicsModel(cfg, channel_names)
    x = torch.randn(2, cfg["data"]["input_len"], len(channel_names), 32, 48)
    y = model(x)
    print("input :", tuple(x.shape))
    print("output:", tuple(y.shape))
    assert y.shape == (2, cfg["data"]["pred_len"], 1, 32, 48)


if __name__ == "__main__":
    main()

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names
from src.stv.engine import evaluate
from src.stv.model import STVDynamicsModel
from src.stv.utils import default_device, load_config


def load_checkpoint(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def loss_kwargs(cfg: dict) -> dict:
    training = cfg["training"]
    return {
        "mae_weight": float(training.get("loss_mae_weight", 0.0)),
        "tendency_weight": float(training.get("tendency_loss_weight", 0.0)),
        "tendency_threshold": float(training.get("tendency_loss_threshold", 0.5)),
        "gradient_weight": float(training.get("gradient_loss_weight", 0.0)),
        "signed_odam_reg_weight": float(training.get("signed_odam_reg_weight", 0.0)),
        "weak_contribution_weight": float(training.get("weak_contribution_weight", 0.0)),
        "signed_odam_threshold": float(training.get("signed_odam_threshold", 0.5)),
        "weak_tendency_threshold": float(training.get("weak_tendency_threshold", 0.2)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt = load_checkpoint(args.checkpoint)
    channel_names = ckpt.get("channel_names", build_channel_names(cfg))
    stats = ChannelStats(
        mean=np.asarray(ckpt["stats_mean"], dtype=np.float32),
        std=np.asarray(ckpt["stats_std"], dtype=np.float32),
    )
    test_ds = NetCDFSequenceDataset(cfg["data"], "test", channel_names, stats=stats)
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    device = default_device()
    model = STVDynamicsModel(cfg, channel_names).to(device)
    model.load_state_dict(ckpt["model"])
    metrics = evaluate(
        model,
        test_loader,
        device,
        **loss_kwargs(cfg),
        split="test",
    )
    print(metrics)


if __name__ == "__main__":
    main()

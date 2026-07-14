import argparse
import json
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
from src.stv.utils import default_device, ensure_dir, load_config
from scripts.visualization import save_test_sample_maps


def load_checkpoint(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-vis", type=int, default=3, help="Number of first-batch samples to visualize.")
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
    out_dir = ensure_dir(cfg["output_dir"])
    metrics = evaluate(
        model,
        test_loader,
        device,
        mae_weight=float(cfg["training"].get("loss_mae_weight", 0.0)),
        split="test",
    )
    print(metrics)
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if args.num_vis > 0:
        model.eval()
        batch = next(iter(test_loader))
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        with torch.no_grad():
            pred = model(x)
        save_test_sample_maps(
            pred.detach().cpu().numpy(),
            y.detach().cpu().numpy(),
            mask.detach().cpu().numpy(),
            out_dir / "test_visualizations",
            max_samples=args.num_vis,
        )
        print(f"Saved test visualizations to {out_dir / 'test_visualizations'}")


if __name__ == "__main__":
    main()

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names, compute_channel_stats
from src.stv.engine import evaluate, train_one_epoch
from src.stv.model import STVDynamicsModel
from src.stv.utils import default_device, ensure_dir, load_config, save_checkpoint, set_seed
from scripts.visualization import append_history_row, plot_training_curves, write_history_json


def load_checkpoint(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def stats_signature(cfg: dict, channel_names: list[str]) -> dict:
    data_cfg = cfg["data"]
    return {
        "channels": channel_names,
        "sst_path": data_cfg.get("sst_path"),
        "wind_path": data_cfg.get("wind_path"),
        "sla_path": data_cfg.get("sla_path"),
        "heat_path": data_cfg.get("heat_path"),
        "ocean_mask_path": data_cfg.get("ocean_mask_path"),
        "ocean_mask_var": data_cfg.get("ocean_mask_var", "ocean_mask"),
        "train_start": data_cfg.get("train_start"),
        "train_end": data_cfg.get("train_end"),
        "input_len": data_cfg.get("input_len"),
    }


# python scripts/train.py --config configs/stvformer_dynamics.yaml
# python scripts/train.py --config configs/stvformer_dynamics.yaml --resume outputs/stvformer_no_odam_mask_0utc/last.pt
# python scripts/test.py --config configs/stvformer_dynamics.yaml --checkpoint outputs/stvformer_no_odam_mask_0utc/best.pt
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None, help="Path to a checkpoint to resume training from.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    out_dir = ensure_dir(cfg["output_dir"])
    device = default_device()
    history_csv = out_dir / "history.csv"
    history_json = out_dir / "history.json"
    curves_path = out_dir / "training_curves.png"

    channel_names = build_channel_names(cfg)
    signature = stats_signature(cfg, channel_names)
    stats_path = out_dir / "channel_stats.json"
    stats = None
    if bool(cfg["data"].get("stats_cache", True)) and stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("signature") == signature:
            stats = ChannelStats(
                mean=np.asarray(payload["mean"], dtype=np.float32),
                std=np.asarray(payload["std"], dtype=np.float32),
            )
            print(f"Loaded cached channel stats from {stats_path}")
        else:
            print(f"Ignoring stale channel stats cache: {stats_path}")
    if stats is None:
        print("Computing channel stats...")
        train_base = NetCDFSequenceDataset(cfg["data"], "train", channel_names)
        stats = compute_channel_stats(train_base, cfg["data"].get("stats_max_samples"))
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "signature": signature,
                    "channels": channel_names,
                    "mean": stats.mean.tolist(),
                    "std": stats.std.tolist(),
                },
                f,
                indent=2,
            )
    train_ds = NetCDFSequenceDataset(cfg["data"], "train", channel_names, stats=stats)
    val_ds = NetCDFSequenceDataset(cfg["data"], "val", channel_names, stats=stats)

    num_workers = int(cfg["data"].get("num_workers", 0))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    model = STVDynamicsModel(cfg, channel_names).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
    )
    amp_enabled = bool(cfg["training"].get("amp", True)) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best = float("inf")
    start_epoch = 1
    bad_epochs = 0
    early_stopping_patience = int(cfg["training"].get("early_stopping_patience", 0))
    total_epochs = int(cfg["training"]["epochs"])
    resume_path = args.resume or cfg["training"].get("resume")
    if resume_path:
        ckpt = load_checkpoint(resume_path)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        best = float(ckpt.get("best", ckpt.get("val", {}).get("loss", best)))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch}. best={best:.6f} bad_epochs={bad_epochs}")

    for epoch in range(start_epoch, total_epochs + 1):
        print(f"Starting epoch {epoch}/{total_epochs}")
        tr = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            mae_weight=float(cfg["training"].get("loss_mae_weight", 0.0)),
            grad_clip=float(cfg["training"].get("grad_clip", 0.0)),
            amp=amp_enabled,
            desc=f"train epoch {epoch}/{total_epochs}",
        )
        va = evaluate(
            model,
            val_loader,
            device,
            mae_weight=float(cfg["training"].get("loss_mae_weight", 0.0)),
            split=f"val epoch {epoch}/{total_epochs}",
        )
        print(
            f"epoch={epoch:03d}/{total_epochs:03d} "
            f"train_loss={tr['loss']:.6f} train_mse={tr['mse']:.6f} "
            f"train_rmse_C={tr['rmse']:.6f} train_mae_C={tr['mae']:.6f} "
            f"val_loss={va['loss']:.6f} val_mse={va['mse']:.6f} "
            f"val_rmse_C={va['rmse']:.6f} val_mae_C={va['mae']:.6f}"
        )

        history_row = {
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_mse": tr["mse"],
            "train_rmse_C": tr["rmse"],
            "train_mae_C": tr["mae"],
            "val_loss": va["loss"],
            "val_mse": va["mse"],
            "val_rmse_C": va["rmse"],
            "val_mae_C": va["mae"],
        }
        history = append_history_row(history_csv, history_row)
        write_history_json(history_json, history)
        plot_training_curves(history, curves_path)

        improved = va["loss"] < best
        if improved:
            bad_epochs = 0
        else:
            bad_epochs += 1

        payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": cfg,
            "channel_names": channel_names,
            "stats_mean": stats.mean.tolist(),
            "stats_std": stats.std.tolist(),
            "val": va,
            "best": min(best, va["loss"]),
            "bad_epochs": bad_epochs,
        }
        if improved:
            best = va["loss"]
            payload["best"] = best
            save_checkpoint(str(out_dir / "best.pt"), **payload)
        save_checkpoint(str(out_dir / "last.pt"), **payload)
        if epoch % int(cfg["training"].get("save_every", 5)) == 0:
            save_checkpoint(str(out_dir / f"epoch_{epoch:03d}.pt"), **payload)

        if early_stopping_patience > 0 and bad_epochs >= early_stopping_patience:
            print(
                f"Early stopping triggered at epoch {epoch}: "
                f"val_loss did not improve for {bad_epochs} consecutive epochs."
            )
            break


if __name__ == "__main__":
    main()

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import NetCDFSequenceDataset, build_channel_names, compute_channel_stats
from src.stv.engine import evaluate, train_one_epoch
from src.stv.model import STVDynamicsModel
from src.stv.utils import default_device, ensure_dir, load_config, save_checkpoint, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None, help="Path to a checkpoint to resume training from.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    out_dir = ensure_dir(cfg["output_dir"])
    device = default_device()

    channel_names = build_channel_names(cfg)
    train_base = NetCDFSequenceDataset(cfg["data"], "train", channel_names)
    stats = compute_channel_stats(train_base, cfg["data"].get("stats_max_samples"))
    train_ds = NetCDFSequenceDataset(cfg["data"], "train", channel_names, stats=stats)
    val_ds = NetCDFSequenceDataset(cfg["data"], "val", channel_names, stats=stats)

    with open(out_dir / "channel_stats.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "channels": channel_names,
                "mean": stats.mean.tolist(),
                "std": stats.std.tolist(),
            },
            f,
            indent=2,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["data"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    model = STVDynamicsModel(cfg, channel_names).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["training"].get("amp", True)) and torch.cuda.is_available())

    best = float("inf")
    start_epoch = 1
    bad_epochs = 0
    early_stopping_patience = int(cfg["training"].get("early_stopping_patience", 0))
    resume_path = args.resume or cfg["training"].get("resume")
    if resume_path:
        ckpt = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        best = float(ckpt.get("best", ckpt.get("val", {}).get("loss", best)))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch}. best={best:.6f} bad_epochs={bad_epochs}")

    for epoch in range(start_epoch, int(cfg["training"]["epochs"]) + 1):
        tr = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            mae_weight=float(cfg["training"].get("loss_mae_weight", 0.0)),
            grad_clip=float(cfg["training"].get("grad_clip", 0.0)),
            amp=bool(cfg["training"].get("amp", True)) and torch.cuda.is_available(),
        )
        va = evaluate(
            model,
            val_loader,
            device,
            mae_weight=float(cfg["training"].get("loss_mae_weight", 0.0)),
            split="val",
        )
        print(
            f"epoch={epoch:03d} "
            f"train_loss={tr['loss']:.6f} train_mse={tr['mse']:.6f} "
            f"train_rmse={tr['rmse']:.6f} train_mae={tr['mae']:.6f} "
            f"val_loss={va['loss']:.6f} val_mse={va['mse']:.6f} "
            f"val_rmse={va['rmse']:.6f} val_mae={va['mae']:.6f}"
        )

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
            "stats_mean": stats.mean,
            "stats_std": stats.std,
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

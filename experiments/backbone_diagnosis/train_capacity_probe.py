from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names, compute_channel_stats
from src.stv.engine import evaluate, train_one_epoch
from src.stv.model_factory import build_model
from src.stv.utils import attach_runtime_channel_stats, default_device, ensure_dir, load_config, save_checkpoint, set_seed


def clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
        "amplitude_loss_weight": float(training.get("amplitude_loss_weight", 0.0)),
        "amplitude_loss_threshold": float(training.get("amplitude_loss_threshold", 0.5)),
        "weak_amplitude_suppression_weight": float(training.get("weak_amplitude_suppression_weight", 0.0)),
        "weak_amplitude_threshold": float(training.get("weak_amplitude_threshold", 0.2)),
        "cooling_gate_supervision_weight": float(training.get("cooling_gate_supervision_weight", 0.0)),
        "cooling_gate_threshold": float(training.get("cooling_gate_threshold", 0.5)),
        "cooling_warming_protection_weight": float(training.get("cooling_warming_protection_weight", 0.0)),
    }


def stats_signature(cfg: dict, channel_names: list) -> dict:
    data_cfg = cfg["data"]
    return {
        "channels": channel_names,
        "sst_path": data_cfg.get("sst_path"),
        "wind_path": data_cfg.get("wind_path"),
        "sla_path": data_cfg.get("sla_path"),
        "heat_path": data_cfg.get("heat_path"),
        "external_path": data_cfg.get("external_path"),
        "external_paths": data_cfg.get("external_paths"),
        "ocean_mask_path": data_cfg.get("ocean_mask_path"),
        "ocean_mask_var": data_cfg.get("ocean_mask_var", "ocean_mask"),
        "use_sst_anomaly": data_cfg.get("use_sst_anomaly", False),
        "climatology_path": data_cfg.get("climatology_path"),
        "climatology_var": data_cfg.get("climatology_var", "sst_climatology"),
        "train_start": data_cfg.get("train_start"),
        "train_end": data_cfg.get("train_end"),
        "input_len": data_cfg.get("input_len"),
        "window_stride": data_cfg.get("window_stride", 1),
        "train_stride": data_cfg.get("train_stride", data_cfg.get("window_stride", 1)),
        "stats_max_samples": data_cfg.get("stats_max_samples"),
    }


def maybe_subset(dataset: NetCDFSequenceDataset, max_samples: Optional[int]) -> Union[NetCDFSequenceDataset, Subset]:
    if max_samples is None:
        return dataset
    n = min(len(dataset), int(max_samples))
    return Subset(dataset, list(range(n)))


def build_loader(dataset, cfg: dict, shuffle: bool) -> DataLoader:
    num_workers = int(cfg["data"].get("num_workers", 0))
    return DataLoader(
        dataset,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def write_history(out_dir: Path, rows: list[Dict[str, float]]) -> None:
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    if not rows:
        return
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_or_compute_stats(cfg: dict, channel_names: list, out_dir: Path) -> ChannelStats:
    signature = stats_signature(cfg, channel_names)
    stats_path = out_dir / "channel_stats.json"
    if bool(cfg["data"].get("stats_cache", True)) and stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("signature") == signature:
            print(f"Loaded cached channel stats from {stats_path}")
            return ChannelStats(
                mean=np.asarray(payload["mean"], dtype=np.float32),
                std=np.asarray(payload["std"], dtype=np.float32),
            )
        print(f"Ignoring stale channel stats cache: {stats_path}")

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
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    probe_cfg = cfg.get("capacity_probe", {})
    set_seed(int(cfg.get("seed", 42)))
    out_dir = ensure_dir(cfg["output_dir"])
    device = default_device()

    channel_names = build_channel_names(cfg)
    stats = load_or_compute_stats(cfg, channel_names, out_dir)
    attach_runtime_channel_stats(cfg, channel_names, stats)

    train_base = NetCDFSequenceDataset(cfg["data"], "train", channel_names, stats=stats)
    val_base = NetCDFSequenceDataset(cfg["data"], "val", channel_names, stats=stats)
    train_ds = maybe_subset(train_base, probe_cfg.get("train_max_samples"))
    if bool(probe_cfg.get("val_from_train", False)):
        val_ds = maybe_subset(train_base, probe_cfg.get("val_max_samples", probe_cfg.get("train_max_samples")))
    else:
        val_ds = maybe_subset(val_base, probe_cfg.get("val_max_samples"))

    train_loader = build_loader(train_ds, cfg, shuffle=True)
    train_eval_loader = build_loader(train_ds, cfg, shuffle=False)
    val_loader = build_loader(val_ds, cfg, shuffle=False)

    print(f"Train samples: {len(train_ds)}")
    print(f"Val samples: {len(val_ds)}")
    print(f"Output dir: {out_dir}")

    model = build_model(cfg, channel_names).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
    )
    amp_enabled = bool(cfg["training"].get("amp", True)) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best = float("inf")
    bad_epochs = 0
    start_epoch = 1
    history = []
    resume_path = args.resume or cfg["training"].get("resume")
    if resume_path:
        ckpt = load_checkpoint(resume_path)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        best = float(ckpt.get("best", best))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        history = list(ckpt.get("history", []))
        print(f"Resumed from {resume_path} at epoch {start_epoch}. best={best:.6f}")

    total_epochs = int(cfg["training"]["epochs"])
    patience = int(cfg["training"].get("early_stopping_patience", 0))
    monitor = str(probe_cfg.get("monitor", "val_loss"))
    if monitor not in {"val_loss", "train_eval_loss"}:
        raise ValueError("capacity_probe.monitor must be 'val_loss' or 'train_eval_loss'")

    for epoch in range(start_epoch, total_epochs + 1):
        print(f"Starting epoch {epoch}/{total_epochs}")
        tr = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            grad_clip=float(cfg["training"].get("grad_clip", 0.0)),
            amp=amp_enabled,
            accumulation_steps=int(cfg["training"].get("accumulation_steps", 1)),
            **loss_kwargs(cfg),
            desc=f"train epoch {epoch}/{total_epochs}",
        )
        clear_cuda_cache()
        tr_eval = evaluate(
            model,
            train_eval_loader,
            device,
            **loss_kwargs(cfg),
            split=f"train-eval epoch {epoch}/{total_epochs}",
        )
        clear_cuda_cache()
        va = evaluate(
            model,
            val_loader,
            device,
            **loss_kwargs(cfg),
            split=f"val epoch {epoch}/{total_epochs}",
        )
        clear_cuda_cache()

        row = {
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_mse": tr["mse"],
            "train_rmse_C": tr["rmse"],
            "train_mae_C": tr["mae"],
            "train_eval_loss": tr_eval["loss"],
            "train_eval_mse": tr_eval["mse"],
            "train_eval_rmse_C": tr_eval["rmse"],
            "train_eval_mae_C": tr_eval["mae"],
            "val_loss": va["loss"],
            "val_mse": va["mse"],
            "val_rmse_C": va["rmse"],
            "val_mae_C": va["mae"],
        }
        history.append(row)
        print(
            f"epoch={epoch:03d}/{total_epochs:03d} "
            f"train_rmse_C={tr['rmse']:.6f} train_mae_C={tr['mae']:.6f} "
            f"train_eval_rmse_C={tr_eval['rmse']:.6f} train_eval_mae_C={tr_eval['mae']:.6f} "
            f"val_rmse_C={va['rmse']:.6f} val_mae_C={va['mae']:.6f} "
            f"monitor_{monitor}={row[monitor]:.6f}"
        )
        write_history(out_dir, history)

        current = float(row[monitor])
        improved = current < best
        if improved:
            best = current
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
            "train": tr,
            "train_eval": tr_eval,
            "val": va,
            "best": best,
            "bad_epochs": bad_epochs,
            "history": history,
            "monitor": monitor,
        }
        if improved:
            save_checkpoint(str(out_dir / "best.pt"), **payload)
        save_checkpoint(str(out_dir / "last.pt"), **payload)
        if epoch % int(cfg["training"].get("save_every", 10)) == 0:
            save_checkpoint(str(out_dir / f"epoch_{epoch:03d}.pt"), **payload)

        if patience > 0 and bad_epochs >= patience:
            print(f"Early stopping triggered at epoch {epoch}: {monitor} did not improve for {bad_epochs} epochs.")
            break


if __name__ == "__main__":
    main()

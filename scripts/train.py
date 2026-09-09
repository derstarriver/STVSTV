import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names, compute_channel_stats, compute_strong_tendency_sample_weights
from src.stv.engine import evaluate, train_one_epoch
from src.stv.model_factory import build_model
from src.stv.utils import attach_runtime_channel_stats, default_device, ensure_dir, load_config, save_checkpoint, set_seed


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
        "return_future_forcing_channels": data_cfg.get("return_future_forcing_channels", []),
        "return_future_wind_proxy_channels": data_cfg.get("return_future_wind_proxy_channels", []),
    }


def sampler_signature(cfg: dict) -> dict:
    data_cfg = cfg["data"]
    sampler_cfg = cfg["training"].get("strong_tendency_sampler", {})
    return {
        "sst_path": data_cfg.get("sst_path"),
        "ocean_mask_path": data_cfg.get("ocean_mask_path"),
        "ocean_mask_var": data_cfg.get("ocean_mask_var", "ocean_mask"),
        "use_sst_anomaly": data_cfg.get("use_sst_anomaly", False),
        "climatology_path": data_cfg.get("climatology_path"),
        "climatology_var": data_cfg.get("climatology_var", "sst_climatology"),
        "train_start": data_cfg.get("train_start"),
        "train_end": data_cfg.get("train_end"),
        "input_len": data_cfg.get("input_len"),
        "pred_len": data_cfg.get("pred_len"),
        "window_stride": data_cfg.get("window_stride", 1),
        "train_stride": data_cfg.get("train_stride", data_cfg.get("window_stride", 1)),
        "return_future_forcing_channels": data_cfg.get("return_future_forcing_channels", []),
        "return_future_wind_proxy_channels": data_cfg.get("return_future_wind_proxy_channels", []),
        "external_path": data_cfg.get("external_path"),
        "external_paths": data_cfg.get("external_paths"),
        "threshold": sampler_cfg.get("threshold", 0.5),
        "alpha": sampler_cfg.get("alpha", 2.0),
        "power": sampler_cfg.get("power", 1.0),
    }


def build_train_sampler(cfg: dict, train_ds: NetCDFSequenceDataset, out_dir: Path) -> WeightedRandomSampler:
    sampler_cfg = cfg["training"].get("strong_tendency_sampler", {})
    signature = sampler_signature(cfg)
    cache_path = out_dir / "strong_tendency_sampler_weights.npz"
    weights = None
    scores = None
    if bool(sampler_cfg.get("cache", True)) and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        cached_signature = cached["signature"].item()
        if cached_signature == signature and int(cached["length"]) == len(train_ds):
            weights = cached["weights"].astype(np.float32)
            scores = cached["scores"].astype(np.float32)
            print(f"Loaded cached strong tendency sampler weights from {cache_path}")
        else:
            print(f"Ignoring stale strong tendency sampler cache: {cache_path}")
    if weights is None:
        print("Computing strong tendency sampler weights...")
        weights, scores = compute_strong_tendency_sample_weights(
            train_ds,
            threshold=float(sampler_cfg.get("threshold", 0.5)),
            alpha=float(sampler_cfg.get("alpha", 2.0)),
            power=float(sampler_cfg.get("power", 1.0)),
        )
        if bool(sampler_cfg.get("cache", True)):
            np.savez(
                cache_path,
                signature=np.asarray(signature, dtype=object),
                length=np.asarray(len(train_ds), dtype=np.int64),
                weights=weights,
                scores=scores,
            )
    print(
        "Strong tendency sampler: "
        f"score_mean={float(np.mean(scores)):.6f} score_max={float(np.max(scores)):.6f} "
        f"weight_min={float(np.min(weights)):.3f} weight_max={float(np.max(weights)):.3f}"
    )
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=int(sampler_cfg.get("num_samples", len(train_ds))),
        replacement=bool(sampler_cfg.get("replacement", True)),
    )

#4444
# python scripts/train.py --config configs/stvformer_dynamics.yaml
# python scripts/train.py --config configs/ablation_signed_gated_odam_decoder_sampler.yaml --resume outputs/stvformer_signed_gated_odam_decoder_sampler/last.pt
# python scripts/test.py --config configs/ablation_gated_odam_plain_loss.yaml --checkpoint outputs/stvformer_gated_residual_odam_plain_loss/best.pt

#
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train.py --config configs/stvformer_dynamics.yaml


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
    signature = stats_signature(cfg, channel_names)
    stats_path = out_dir / "channel_stats.json"
    stats = None
    if bool(cfg["data"].get("stats_cache", True)) and stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("signature") == signature or (
            "signature" not in payload and payload.get("channels") == channel_names and not cfg["data"].get("ocean_mask_path")
        ):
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
    print(f"Train samples: {len(train_ds)}")
    print(f"Val samples: {len(val_ds)}")
    attach_runtime_channel_stats(cfg, channel_names, stats)

    num_workers = int(cfg["data"].get("num_workers", 0))
    train_sampler = None
    if bool(cfg["training"].get("strong_tendency_sampler", {}).get("enabled", False)):
        train_sampler = build_train_sampler(cfg, train_ds, out_dir)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=train_sampler is None,
        sampler=train_sampler,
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

    model = build_model(cfg, channel_names).to(device)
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
            grad_clip=float(cfg["training"].get("grad_clip", 0.0)),
            amp=amp_enabled,
            accumulation_steps=int(cfg["training"].get("accumulation_steps", 1)),
            **loss_kwargs(cfg),
            desc=f"train epoch {epoch}/{total_epochs}",
        )
        va = evaluate(
            model,
            val_loader,
            device,
            **loss_kwargs(cfg),
            split=f"val epoch {epoch}/{total_epochs}",
        )
        print(
            f"epoch={epoch:03d}/{total_epochs:03d} "
            f"train_loss={tr['loss']:.6f} train_mse={tr['mse']:.6f} "
            f"train_rmse_C={tr['rmse']:.6f} train_mae_C={tr['mae']:.6f} "
            f"val_loss={va['loss']:.6f} val_mse={va['mse']:.6f} "
            f"val_rmse_C={va['rmse']:.6f} val_mae_C={va['mae']:.6f}"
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

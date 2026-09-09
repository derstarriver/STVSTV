from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader, Subset


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.atmosoceannet_reproduction.dataset import (  # noqa: E402
    OISSTSSTSequenceDataset,
    build_datasets_from_config,
)
from experiments.atmosoceannet_reproduction.engine import (  # noqa: E402
    evaluate_one_epoch,
    train_one_epoch,
)
from experiments.atmosoceannet_reproduction.forecast_task import (  # noqa: E402
    SSTForecastTask,
)
from experiments.atmosoceannet_reproduction.models import (  # noqa: E402
    build_ocean_unet,
    count_trainable_parameters,
)
from experiments.atmosoceannet_reproduction.normalization import (  # noqa: E402
    SSTNormalization,
)
from experiments.atmosoceannet_reproduction.runtime import (  # noqa: E402
    atomic_json_dump,
    atomic_torch_save,
    capture_rng_state,
    load_checkpoint,
    load_config,
    restore_rng_state,
    save_yaml,
    select_device,
    set_seed,
)
from experiments.atmosoceannet_reproduction.samplers import (  # noqa: E402
    YearGroupedShuffleSampler,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the SST-only Direct/TS U-Net baseline.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument(
        "--overfit-samples",
        type=int,
        default=None,
        help="Use the first N training samples for both train and validation diagnostics.",
    )
    return parser.parse_args()


def _make_scaler(enabled: bool) -> Any:
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _resolve_output(cfg: Dict[str, Any], requested: Optional[str]) -> Path:
    if requested:
        return Path(requested).expanduser().resolve()
    configured = cfg.get("experiment", {}).get("output_dir")
    if not configured:
        raise ValueError("Provide --output-dir or set experiment.output_dir")
    return Path(configured).expanduser().resolve()


def _normalization_from_config(cfg: Dict[str, Any]) -> SSTNormalization:
    stats_path = cfg.get("normalization", {}).get("stats_path")
    if not stats_path:
        raise ValueError("Config must set normalization.stats_path")
    return SSTNormalization.load(stats_path)


def _build_train_loader(
    dataset: OISSTSSTSequenceDataset | Subset,
    base_dataset: OISSTSSTSequenceDataset,
    training_cfg: Dict[str, Any],
    seed: int,
) -> tuple[DataLoader, Optional[YearGroupedShuffleSampler]]:
    num_workers = int(training_cfg.get("num_workers", 0))
    batch_size = int(training_cfg["batch_size"])
    strategy = str(training_cfg.get("sampling", "year_grouped"))
    sampler: Optional[YearGroupedShuffleSampler] = None
    shuffle = False
    if isinstance(dataset, Subset):
        shuffle = True
    elif strategy == "year_grouped":
        sampler = YearGroupedShuffleSampler(base_dataset, seed=seed)
    elif strategy == "random":
        shuffle = True
    elif strategy != "sequential":
        raise ValueError(f"Unsupported training.sampling strategy: {strategy!r}")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=False,
    )
    return loader, sampler


def _build_eval_loader(dataset: Any, training_cfg: Dict[str, Any]) -> DataLoader:
    num_workers = int(training_cfg.get("num_workers", 0))
    return DataLoader(
        dataset,
        batch_size=int(training_cfg["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=False,
    )


def _epoch_console_line(epoch: int, total_epochs: int, split: str, result: Dict[str, Any]) -> str:
    overall = result["physical"]["overall"]
    paper = result["physical"]["paper_table_average"]
    return (
        f"epoch={epoch:03d}/{total_epochs:03d} {split}_loss={result['loss']:.6f} "
        f"{split}_mse_C2={overall['mse_C2']:.6f} "
        f"{split}_rmse_C={overall['rmse_C']:.6f} "
        f"{split}_mae_C={overall['mae_C']:.6f} "
        f"{split}_paper_avg_rmse_C={paper['rmse_C']:.6f}"
    )


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    cfg = load_config(config_path)
    for section in ("data", "task", "model", "training"):
        if section not in cfg:
            raise KeyError(f"Config is missing top-level section {section!r}")
    training_cfg = cfg["training"]
    seed = int(cfg.get("seed", 42))
    deterministic = bool(training_cfg.get("deterministic", False))
    set_seed(seed, deterministic=deterministic)
    device = select_device(args.device)
    output_dir = _resolve_output(cfg, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    catalog, datasets = build_datasets_from_config(cfg["data"])
    if "train" not in datasets or "val" not in datasets:
        raise ValueError("Training requires non-overlapping data.splits.train and data.splits.val")
    train_dataset: OISSTSSTSequenceDataset | Subset = datasets["train"]
    val_dataset: OISSTSSTSequenceDataset | Subset = datasets["val"]
    if args.overfit_samples is not None:
        if args.overfit_samples < 1:
            raise ValueError("overfit-samples must be >= 1")
        count = min(int(args.overfit_samples), len(datasets["train"]))
        indices = list(range(count))
        train_dataset = Subset(datasets["train"], indices)
        val_dataset = Subset(datasets["train"], indices)

    resume_path = Path(args.resume).expanduser().resolve() if args.resume else None
    resume_payload: Optional[Dict[str, Any]] = None
    if resume_path is not None:
        resume_payload = load_checkpoint(resume_path, map_location=device)
        normalization = SSTNormalization.from_dict(resume_payload["normalization"])
    else:
        normalization = _normalization_from_config(cfg)
    task = SSTForecastTask(cfg["task"]["mode"], normalization)
    model = build_ocean_unet(cfg).to(device)

    train_loader, train_sampler = _build_train_loader(
        train_dataset,
        datasets["train"],
        training_cfg,
        seed,
    )
    val_loader = _build_eval_loader(val_dataset, training_cfg)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg.get("weight_decay", 0.0)),
    )
    scheduler_cfg = training_cfg.get("scheduler", {})
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(scheduler_cfg.get("factor", 0.5)),
        patience=int(scheduler_cfg.get("patience", 4)),
        min_lr=float(scheduler_cfg.get("min_lr", 1e-6)),
    )
    amp_enabled = bool(training_cfg.get("amp", True)) and device.type == "cuda"
    scaler = _make_scaler(amp_enabled)

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []
    if resume_payload is not None:
        saved_mode = str(resume_payload.get("task_mode", ""))
        if saved_mode and saved_mode != task.mode:
            raise ValueError(
                f"Checkpoint task mode {saved_mode!r} differs from config mode {task.mode!r}"
            )
        model.load_state_dict(resume_payload["model"])
        optimizer.load_state_dict(resume_payload["optimizer"])
        if "scheduler" in resume_payload:
            scheduler.load_state_dict(resume_payload["scheduler"])
        if "scaler" in resume_payload:
            scaler.load_state_dict(resume_payload["scaler"])
        start_epoch = int(resume_payload["epoch"]) + 1
        best_val_loss = float(resume_payload.get("best_val_loss", best_val_loss))
        best_epoch = int(resume_payload.get("best_epoch", 0))
        bad_epochs = int(resume_payload.get("bad_epochs", 0))
        history = list(resume_payload.get("history", []))
        restore_rng_state(resume_payload.get("rng_state"))

    total_epochs = int(args.epochs or training_cfg["epochs"])
    if total_epochs < start_epoch:
        raise ValueError(
            f"Requested total epochs={total_epochs}, but resume starts at epoch={start_epoch}"
        )
    pred_len = int(cfg["data"].get("pred_len", 7))
    mae_weight = float(training_cfg.get("loss_mae_weight", 0.0))
    grad_clip = float(training_cfg.get("grad_clip", 0.0))
    patience = int(training_cfg.get("early_stopping_patience", 10))
    min_delta = float(training_cfg.get("early_stopping_min_delta", 0.0))
    save_every = int(training_cfg.get("save_every", 10))
    history_path = output_dir / "history.jsonl"
    history_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in history),
        encoding="utf-8",
    )
    save_yaml(cfg, output_dir / "config_resolved.yaml")
    atomic_json_dump(normalization.to_dict(), output_dir / "normalization.json")

    print("\n========== SST-ONLY U-NET TRAINING ==========")
    print(f"mode: {task.mode} | device: {device} | amp: {amp_enabled}")
    print(f"train samples: {len(train_dataset)} | val samples: {len(val_dataset)}")
    print(f"grid: {catalog.height}x{catalog.width} | ocean pixels: {int(catalog.ocean_mask.sum())}")
    print(f"trainable parameters: {count_trainable_parameters(model):,}")
    print(f"output: {output_dir}")
    if resume_path is not None:
        print(
            f"resume: {resume_path} | start_epoch={start_epoch} | "
            f"best_val_loss={best_val_loss:.6f}"
        )
    print("==============================================\n")

    training_started = time.perf_counter()
    stopped_early = False
    for epoch in range(start_epoch, total_epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_result = train_one_epoch(
            model=model,
            loader=train_loader,
            task=task,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            pred_len=pred_len,
            mae_weight=mae_weight,
            grad_clip=grad_clip,
            amp_enabled=amp_enabled,
            description=f"train {epoch}/{total_epochs}",
            max_batches=args.max_train_batches,
        )
        val_result = evaluate_one_epoch(
            model=model,
            loader=val_loader,
            task=task,
            device=device,
            pred_len=pred_len,
            mae_weight=mae_weight,
            amp_enabled=amp_enabled,
            description=f"val {epoch}/{total_epochs}",
            max_batches=args.max_val_batches,
        )
        scheduler.step(float(val_result["loss"]))
        learning_rate = float(optimizer.param_groups[0]["lr"])
        print(_epoch_console_line(epoch, total_epochs, "train", train_result))
        print(_epoch_console_line(epoch, total_epochs, "val", val_result))
        print(f"learning_rate={learning_rate:.8g}")

        improved = float(val_result["loss"]) < best_val_loss - min_delta
        if improved:
            best_val_loss = float(val_result["loss"])
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
        epoch_record = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train": train_result,
            "val": val_result,
            "improved": improved,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "bad_epochs": bad_epochs,
        }
        history.append(epoch_record)
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_record, ensure_ascii=False) + "\n")

        checkpoint = {
            "format_version": 1,
            "epoch": epoch,
            "task_mode": task.mode,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "config": cfg,
            "normalization": normalization.to_dict(),
            "train": train_result,
            "val": val_result,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "bad_epochs": bad_epochs,
            "history": history,
            "rng_state": capture_rng_state(),
        }
        if improved:
            atomic_torch_save(checkpoint, output_dir / "best.pt")
        atomic_torch_save(checkpoint, output_dir / "last.pt")
        if save_every > 0 and epoch % save_every == 0:
            atomic_torch_save(checkpoint, output_dir / f"epoch_{epoch:03d}.pt")

        if patience > 0 and bad_epochs >= patience:
            stopped_early = True
            print(
                f"Early stopping at epoch {epoch}: val_loss did not improve by "
                f"{min_delta} for {bad_epochs} epochs."
            )
            break

    summary = {
        "completed": True,
        "task_mode": task.mode,
        "epochs_completed": history[-1]["epoch"] if history else start_epoch - 1,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "stopped_early": stopped_early,
        "elapsed_seconds": float(time.perf_counter() - training_started),
        "best_checkpoint": str(output_dir / "best.pt"),
        "last_checkpoint": str(output_dir / "last.pt"),
    }
    atomic_json_dump(summary, output_dir / "training_summary.json")
    print("\nTraining finished")
    print(
        f"best epoch: {best_epoch} | best val_loss: {best_val_loss:.6f} | "
        f"stopped_early: {stopped_early}"
    )
    print(f"summary: {output_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()

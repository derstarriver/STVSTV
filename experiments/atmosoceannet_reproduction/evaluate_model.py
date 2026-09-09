from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.atmosoceannet_reproduction.dataset import (  # noqa: E402
    build_datasets_from_config,
)
from experiments.atmosoceannet_reproduction.engine import evaluate_one_epoch  # noqa: E402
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
    load_checkpoint,
    load_config,
    select_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained SST-only U-Net checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--config",
        default=None,
        help="Optional evaluation data protocol. Model settings always come from the checkpoint.",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def write_lead_csv(path: Path, rows: list[Dict[str, Any]]) -> None:
    fields = ("lead_day", "count", "mse_C2", "rmse_C", "mae_C", "bias_C")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    train_cfg = checkpoint["config"]
    eval_cfg = load_config(args.config) if args.config else train_cfg
    data_cfg = eval_cfg["data"]
    catalog, datasets = build_datasets_from_config(data_cfg)
    if args.split not in datasets:
        raise KeyError(f"Unknown split {args.split!r}; available={list(datasets)}")
    dataset = datasets[args.split]

    model = build_ocean_unet(train_cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    normalization = SSTNormalization.from_dict(checkpoint["normalization"])
    task = SSTForecastTask(checkpoint["task_mode"], normalization)
    train_data_cfg = train_cfg["data"]
    if int(data_cfg.get("history_frames", 8)) != int(train_data_cfg.get("history_frames", 8)):
        raise ValueError("Evaluation history_frames differs from the training checkpoint")
    if int(data_cfg.get("pred_len", 7)) != int(train_data_cfg.get("pred_len", 7)):
        raise ValueError("Evaluation pred_len differs from the training checkpoint")

    training_cfg = train_cfg["training"]
    batch_size = int(args.batch_size or training_cfg["batch_size"])
    num_workers = int(
        args.num_workers if args.num_workers is not None else training_cfg.get("num_workers", 0)
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        drop_last=False,
    )
    amp_enabled = bool(training_cfg.get("amp", True)) and device.type == "cuda"
    started = time.perf_counter()
    result = evaluate_one_epoch(
        model=model,
        loader=loader,
        task=task,
        device=device,
        pred_len=int(data_cfg.get("pred_len", 7)),
        mae_weight=float(training_cfg.get("loss_mae_weight", 0.0)),
        amp_enabled=amp_enabled,
        description=f"evaluate {args.split}",
        max_batches=args.max_batches,
    )
    elapsed = time.perf_counter() - started
    complete_split = result["physical"]["num_samples"] == len(dataset)
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "task_mode": task.mode,
        "region": str(data_cfg.get("region", "unknown")),
        "split": args.split,
        "complete_split": complete_split,
        "configured_samples": len(dataset),
        "evaluated_samples": result["physical"]["num_samples"],
        "batch_size": batch_size,
        "num_workers": num_workers,
        "max_batches": args.max_batches,
        "elapsed_seconds": elapsed,
        "trainable_parameters": count_trainable_parameters(model),
        "evaluation_protocol": eval_cfg.get("protocol", {}),
        "catalog": catalog.summary(),
        "dataset": dataset.summary(),
        "normalization": normalization.to_dict(),
        **result,
    }
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_dump(report, output_dir / "metrics.json")
    write_lead_csv(output_dir / "lead_day_metrics.csv", result["physical"]["lead_day"])

    overall = result["physical"]["overall"]
    paper = result["physical"]["paper_table_average"]
    print("\n========== SST MODEL EVALUATION ==========")
    print(
        f"mode: {task.mode} | region: {report['region']} | split: {args.split} | "
        f"epoch: {report['checkpoint_epoch']}"
    )
    print(
        f"samples: {report['evaluated_samples']}/{report['configured_samples']} | "
        f"complete_split: {complete_split}"
    )
    print(
        f"pooled overall: RMSE={overall['rmse_C']:.6f} C | "
        f"MAE={overall['mae_C']:.6f} C | Bias={overall['bias_C']:.6f} C"
    )
    print(
        f"paper-table average: RMSE={paper['rmse_C']:.6f} C | "
        f"MAE={paper['mae_C']:.6f} C | Bias={paper['bias_C']:.6f} C"
    )
    for row in result["physical"]["lead_day"]:
        print(
            f"day{row['lead_day']}: RMSE={row['rmse_C']:.6f} C | "
            f"MAE={row['mae_C']:.6f} C | Bias={row['bias_C']:.6f} C"
        )
    print(f"elapsed: {elapsed:.2f} s")
    print(f"metrics: {output_dir / 'metrics.json'}")
    print("==========================================\n")


if __name__ == "__main__":
    main()

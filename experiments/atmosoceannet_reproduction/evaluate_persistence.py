from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.atmosoceannet_reproduction.dataset import (  # noqa: E402
    build_datasets_from_config,
)
from experiments.atmosoceannet_reproduction.metrics import (  # noqa: E402
    MaskedRegressionAccumulator,
)


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
        raise ValueError("Config must contain a top-level data mapping")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the last-observation SST persistence baseline."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--split",
        default="test",
        help="Configured split name. The paper-reference config contains train/test only.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limit batches for a smoke test. Omit for the complete split.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to experiments/atmosoceannet_reproduction/outputs/.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size < 1:
        raise ValueError("batch-size must be >= 1")
    if args.num_workers < 0:
        raise ValueError("num-workers must be >= 0")
    if args.max_batches is not None and args.max_batches < 1:
        raise ValueError("max-batches must be >= 1")


def write_lead_csv(path: Path, report: Dict[str, Any]) -> None:
    fieldnames = ("lead_day", "count", "mse_C2", "rmse_C", "mae_C", "bias_C")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report["lead_day"])


def evaluate(
    loader: DataLoader,
    pred_len: int,
    max_batches: Optional[int],
) -> Dict[str, Any]:
    accumulator = MaskedRegressionAccumulator(pred_len=pred_len)
    with torch.inference_mode():
        for batch_index, batch in enumerate(
            tqdm(loader, desc="evaluate persistence", unit="batch")
        ):
            if max_batches is not None and batch_index >= max_batches:
                break
            history = batch["sst_history"]
            target = batch["sst_future"]
            ocean_mask = batch["ocean_mask"]
            prediction = history[:, -1:].expand(-1, pred_len, -1, -1, -1)
            accumulator.update(prediction, target, ocean_mask)
    return accumulator.compute()


def main() -> None:
    args = parse_args()
    validate_args(args)
    config_path = Path(args.config).expanduser().resolve()
    cfg = load_yaml(config_path)
    data_cfg = cfg["data"]
    catalog, datasets = build_datasets_from_config(data_cfg)
    if args.split not in datasets:
        available = ", ".join(datasets)
        raise KeyError(f"Unknown split {args.split!r}; available splits: {available}")
    dataset = datasets[args.split]
    pred_len = int(data_cfg.get("pred_len", 7))

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )
    region = str(data_cfg.get("region", "unknown"))
    default_output = Path(__file__).resolve().parent / "outputs" / (
        f"persistence_{region.lower()}_{args.split}"
    )
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir is not None
        else default_output
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    metrics = evaluate(loader, pred_len=pred_len, max_batches=args.max_batches)
    elapsed_seconds = time.perf_counter() - started
    complete_split = metrics["num_samples"] == len(dataset)
    report = {
        "baseline": "persistence_last_observation",
        "region": region,
        "split": args.split,
        "config": str(config_path),
        "protocol": cfg.get("protocol", {}),
        "complete_split": bool(complete_split),
        "configured_samples": int(len(dataset)),
        "evaluated_samples": int(metrics["num_samples"]),
        "batch_size": int(args.batch_size),
        "num_workers": int(args.num_workers),
        "max_batches": args.max_batches,
        "elapsed_seconds": float(elapsed_seconds),
        "catalog": catalog.summary(),
        "dataset": dataset.summary(),
        "metric_definition": {
            "mask": "fixed ocean_mask == 1",
            "pooled_overall": "sum errors over all valid samples/leads/pixels, then reduce",
            "paper_table_average": "arithmetic mean of the seven lead-day metrics",
            "prediction": "repeat the last observed SST for every future lead day",
        },
        **metrics,
    }

    json_path = output_dir / "metrics.json"
    csv_path = output_dir / "lead_day_metrics.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    write_lead_csv(csv_path, report)

    overall = report["overall"]
    paper_average = report["paper_table_average"]
    print("\n========== SST PERSISTENCE BASELINE ==========")
    print(f"region: {region} | split: {args.split}")
    print(
        f"samples: {report['evaluated_samples']}/{report['configured_samples']} | "
        f"complete_split: {report['complete_split']}"
    )
    print(
        f"pooled overall: RMSE={overall['rmse_C']:.6f} C | "
        f"MAE={overall['mae_C']:.6f} C | Bias={overall['bias_C']:.6f} C"
    )
    print(
        f"paper-table average: RMSE={paper_average['rmse_C']:.6f} C | "
        f"MAE={paper_average['mae_C']:.6f} C | "
        f"Bias={paper_average['bias_C']:.6f} C"
    )
    for row in report["lead_day"]:
        print(
            f"day{row['lead_day']}: RMSE={row['rmse_C']:.6f} C | "
            f"MAE={row['mae_C']:.6f} C | Bias={row['bias_C']:.6f} C"
        )
    print(f"elapsed: {elapsed_seconds:.2f} s")
    print(f"metrics: {json_path}")
    print(f"lead CSV: {csv_path}")
    print("================================================\n")


if __name__ == "__main__":
    main()

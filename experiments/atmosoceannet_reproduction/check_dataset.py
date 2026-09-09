from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.atmosoceannet_reproduction.dataset import (  # noqa: E402
    OISSTSSTSequenceDataset,
    build_datasets_from_config,
)


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    return str(value)


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
        raise ValueError("Config must contain a top-level data mapping")
    return payload


def assert_daily_dates(dates: List[str], label: str) -> None:
    index = pd.DatetimeIndex(pd.to_datetime(dates))
    if len(index) > 1 and not np.all(np.diff(index.view("int64")) == 24 * 3600 * 10**9):
        raise AssertionError(f"{label} dates are not daily-continuous: {dates}")


def verify_sample(
    dataset: OISSTSSTSequenceDataset,
    index: int,
    expected_height: Optional[int],
    expected_width: Optional[int],
) -> Dict[str, Any]:
    sample = dataset[index]
    history = sample["sst_history"]
    history_delta = sample["sst_delta_history"]
    future = sample["sst_future"]
    future_delta = sample["sst_delta_future"]
    mask = sample["ocean_mask"]
    height, width = int(history.shape[-2]), int(history.shape[-1])
    expected_shapes = {
        "sst_history": (dataset.history_frames, 1, height, width),
        "sst_delta_history": (dataset.history_frames - 1, 1, height, width),
        "sst_future": (dataset.pred_len, 1, height, width),
        "sst_delta_future": (dataset.pred_len, 1, height, width),
        "ocean_mask": (1, height, width),
    }
    for key, expected in expected_shapes.items():
        actual = tuple(sample[key].shape)
        if actual != expected:
            raise AssertionError(f"{dataset.split}[{index}] {key} shape={actual}, expected={expected}")
        if not torch.isfinite(sample[key]).all():
            raise AssertionError(f"{dataset.split}[{index}] {key} contains NaN or Inf")
    if expected_height is not None and height != expected_height:
        raise AssertionError(f"Grid height={height}, expected={expected_height}")
    if expected_width is not None and width != expected_width:
        raise AssertionError(f"Grid width={width}, expected={expected_width}")
    if not torch.all((mask == 0) | (mask == 1)):
        raise AssertionError("ocean_mask contains values other than 0 and 1")

    reconstructed_history_delta = history[1:] - history[:-1]
    if not torch.allclose(history_delta, reconstructed_history_delta, atol=1e-6, rtol=0.0):
        error = float(torch.max(torch.abs(history_delta - reconstructed_history_delta)))
        raise AssertionError(f"Historical TS conversion mismatch; max_abs_error={error}")
    future_with_anchor = torch.cat([history[-1:], future], dim=0)
    reconstructed_future_delta = future_with_anchor[1:] - future_with_anchor[:-1]
    if not torch.allclose(future_delta, reconstructed_future_delta, atol=1e-6, rtol=0.0):
        error = float(torch.max(torch.abs(future_delta - reconstructed_future_delta)))
        raise AssertionError(f"Future TS conversion mismatch; max_abs_error={error}")
    reconstructed_future = history[-1:] + torch.cumsum(future_delta, dim=0)
    if not torch.allclose(future, reconstructed_future, atol=1e-5, rtol=0.0):
        error = float(torch.max(torch.abs(future - reconstructed_future)))
        raise AssertionError(f"Future SST reconstruction mismatch; max_abs_error={error}")

    all_dates = list(sample["history_dates"]) + list(sample["future_dates"])
    assert_daily_dates(all_dates, f"{dataset.split}[{index}]")
    return {
        "split": dataset.split,
        "index": int(index),
        "history_start": sample["history_dates"][0],
        "history_end": sample["history_dates"][-1],
        "future_start": sample["future_dates"][0],
        "future_end": sample["future_dates"][-1],
        "shapes": {key: list(value) for key, value in expected_shapes.items()},
        "ocean_pixels": int(mask.sum().item()),
        "sst_history_ocean_min": float(history[:, 0][:, mask[0] > 0].min().item()),
        "sst_history_ocean_max": float(history[:, 0][:, mask[0] > 0].max().item()),
    }


def find_cross_year_sample(dataset: OISSTSSTSequenceDataset) -> Optional[int]:
    for index in range(len(dataset)):
        dates = dataset.sample_dates(index)
        all_dates = dates["history_dates"] + dates["future_dates"]
        years = {date[:4] for date in all_dates}
        if len(years) > 1:
            return index
    return None


def verify_split_isolation(datasets: Dict[str, OISSTSSTSequenceDataset]) -> Dict[str, Any]:
    ordered = sorted(
        datasets.values(),
        key=lambda dataset: (dataset.split_start, dataset.split_end, dataset.split),
    )
    intervals = []
    for dataset in ordered:
        first = dataset.sample_dates(0)
        last = dataset.sample_dates(len(dataset) - 1)
        used_start = pd.Timestamp(first["history_dates"][0])
        used_end = pd.Timestamp(last["future_dates"][-1])
        intervals.append((dataset.split, used_start, used_end))
    for previous_dataset, current_dataset in zip(ordered[:-1], ordered[1:]):
        if previous_dataset.split_end >= current_dataset.split_start:
            raise AssertionError(
                f"Configured split overlap: {previous_dataset.split} ends "
                f"{previous_dataset.split_end.date()}, {current_dataset.split} starts "
                f"{current_dataset.split_start.date()}"
            )
    return {
        name: {"used_start": str(start.date()), "used_end": str(end.date())}
        for name, start, end in intervals
    }


def representative_indices(length: int) -> List[int]:
    return sorted({0, length // 2, length - 1})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate AtmosOceanNet SST-only dataset construction.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None, help="Optional JSON report path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    cfg = load_yaml(config_path)
    data_cfg = cfg["data"]
    catalog, datasets = build_datasets_from_config(data_cfg)

    expected_height = data_cfg.get("expected_height")
    expected_width = data_cfg.get("expected_width")
    expected_height = int(expected_height) if expected_height is not None else None
    expected_width = int(expected_width) if expected_width is not None else None
    if expected_height is not None and catalog.height != expected_height:
        raise AssertionError(f"Catalog height={catalog.height}, expected={expected_height}")
    if expected_width is not None and catalog.width != expected_width:
        raise AssertionError(f"Catalog width={catalog.width}, expected={expected_width}")

    split_intervals = verify_split_isolation(datasets)
    sample_reports: List[Dict[str, Any]] = []
    cross_year_reports: Dict[str, Any] = {}
    for split, dataset in datasets.items():
        for index in representative_indices(len(dataset)):
            sample_reports.append(
                verify_sample(dataset, index, expected_height, expected_width)
            )
        cross_year_index = find_cross_year_sample(dataset)
        if cross_year_index is not None:
            cross_report = verify_sample(
                dataset,
                cross_year_index,
                expected_height,
                expected_width,
            )
            cross_year_reports[split] = cross_report
        else:
            cross_year_reports[split] = None

    report = {
        "passed": True,
        "config": str(config_path),
        "catalog": catalog.summary(),
        "datasets": {name: dataset.summary() for name, dataset in datasets.items()},
        "split_intervals": split_intervals,
        "representative_samples": sample_reports,
        "cross_year_samples": cross_year_reports,
    }
    output_path = Path(args.output).expanduser().resolve() if args.output else None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False, default=json_default)

    print("\n========== ATMOSOCEANNET SST DATA CHECK ==========")
    print("passed: True")
    catalog_report = report["catalog"]
    print(
        "catalog: "
        f"{catalog_report['date_start']} to {catalog_report['date_end']} | "
        f"days={catalog_report['days']} | shards={catalog_report['selected_shards']} | "
        f"shape={tuple(catalog_report['shape'])}"
    )
    print(
        "grid: "
        f"lat={catalog_report['lat_first']}..{catalog_report['lat_last']} | "
        f"lon={catalog_report['lon_first']}..{catalog_report['lon_last']} | "
        f"ocean_pixels={catalog_report['ocean_pixels']}"
    )
    for split, dataset in datasets.items():
        split_report = report["datasets"][split]
        cross_report = cross_year_reports[split]
        cross_text = (
            f"{cross_report['history_start']}..{cross_report['future_end']}"
            if cross_report is not None
            else "none"
        )
        print(
            f"{split}: samples={split_report['samples']} stride={split_report['stride']} | "
            f"used={split_intervals[split]['used_start']}..{split_intervals[split]['used_end']} | "
            f"cross_year={cross_text}"
        )
    print("TS conversion identities: passed")
    print("split isolation: passed")
    if output_path is not None:
        print(f"report: {output_path}")
    print("===================================================\n")


if __name__ == "__main__":
    main()

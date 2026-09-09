from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.atmosoceannet_reproduction.dataset import (  # noqa: E402
    build_catalog_from_config,
)
from experiments.atmosoceannet_reproduction.runtime import (  # noqa: E402
    atomic_json_dump,
    load_config,
)


@dataclass
class RunningMoments:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        if values.size == 0:
            return
        if not np.isfinite(values).all():
            raise ValueError("Non-finite ocean values encountered while computing statistics")
        chunk_count = int(values.size)
        chunk_mean = float(values.mean(dtype=np.float64))
        centered = values - chunk_mean
        chunk_m2 = float(np.square(centered).sum(dtype=np.float64))
        if self.count == 0:
            self.count = chunk_count
            self.mean = chunk_mean
            self.m2 = chunk_m2
            return
        delta = chunk_mean - self.mean
        combined = self.count + chunk_count
        self.mean += delta * chunk_count / combined
        self.m2 += chunk_m2 + delta * delta * self.count * chunk_count / combined
        self.count = combined

    def result(self) -> Dict[str, float | int]:
        if self.count < 1:
            raise ValueError("No values were accumulated")
        std = float(np.sqrt(self.m2 / self.count))
        if not np.isfinite(std) or std <= 0:
            raise ValueError(f"Invalid standard deviation: {std}")
        return {"mean": float(self.mean), "std": std, "count": int(self.count)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute leakage-free absolute/delta SST statistics from one split."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--chunk-days", type=int, default=64)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def resolve_output(cfg: Dict[str, Any], requested: str | None) -> Path:
    if requested:
        return Path(requested).expanduser().resolve()
    normalization_cfg = cfg.get("normalization", {})
    stats_path = normalization_cfg.get("stats_path")
    if not stats_path:
        raise ValueError("Provide --output or set normalization.stats_path in the config")
    return Path(stats_path).expanduser().resolve()


def main() -> None:
    args = parse_args()
    if args.chunk_days < 2:
        raise ValueError("chunk-days must be >= 2")
    config_path = Path(args.config).expanduser().resolve()
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    splits = data_cfg.get("splits", {})
    if args.split not in splits:
        raise KeyError(f"Unknown split {args.split!r}; available={list(splits)}")
    split_cfg = splits[args.split]
    split_start = pd.Timestamp(split_cfg["start"]).normalize()
    split_end = pd.Timestamp(split_cfg["end"]).normalize()

    catalog = build_catalog_from_config(data_cfg)
    first_position = int(catalog.dates.searchsorted(split_start, side="left"))
    stop_position = int(catalog.dates.searchsorted(split_end, side="right"))
    if stop_position <= first_position:
        raise ValueError(f"Split {args.split!r} contains no dates")
    assert catalog.ocean_mask is not None
    ocean_mask = catalog.ocean_mask
    absolute = RunningMoments()
    delta = RunningMoments()
    previous: np.ndarray | None = None

    starts = list(range(first_position, stop_position, args.chunk_days))
    for start in tqdm(starts, desc=f"compute SST stats ({args.split})", unit="chunk"):
        length = min(args.chunk_days, stop_position - start)
        values = catalog.load_window(start, length)
        absolute.update(values[:, ocean_mask])
        if previous is None:
            delta_values = np.diff(values, axis=0)
        else:
            delta_values = np.diff(np.concatenate([previous[None], values], axis=0), axis=0)
        delta.update(delta_values[:, ocean_mask])
        previous = values[-1].copy()

    expected_days = len(pd.date_range(split_start, split_end, freq="D"))
    expected_ocean = int(ocean_mask.sum())
    absolute_result = absolute.result()
    delta_result = delta.result()
    expected_absolute_count = expected_days * expected_ocean
    expected_delta_count = (expected_days - 1) * expected_ocean
    if absolute_result["count"] != expected_absolute_count:
        raise AssertionError(
            f"Absolute count={absolute_result['count']}, expected={expected_absolute_count}"
        )
    if delta_result["count"] != expected_delta_count:
        raise AssertionError(f"Delta count={delta_result['count']}, expected={expected_delta_count}")

    output_path = resolve_output(cfg, args.output)
    report = {
        "absolute_sst": absolute_result,
        "delta_sst": delta_result,
        "source": {
            "config": str(config_path),
            "region": str(data_cfg.get("region", "unknown")),
            "split": args.split,
            "date_start": str(split_start.date()),
            "date_end": str(split_end.date()),
            "unique_days": expected_days,
            "ocean_pixels": expected_ocean,
            "sst_units": catalog.units,
            "method": "population moments over unique daily ocean pixels",
        },
    }
    atomic_json_dump(report, output_path)
    print("\n========== SST NORMALIZATION ==========")
    print(
        f"source: {args.split} {split_start.date()}..{split_end.date()} | "
        f"days={expected_days} ocean_pixels={expected_ocean}"
    )
    print(
        f"absolute SST: mean={absolute_result['mean']:.8f} C | "
        f"std={absolute_result['std']:.8f} C | count={absolute_result['count']}"
    )
    print(
        f"daily delta: mean={delta_result['mean']:.8f} C | "
        f"std={delta_result['std']:.8f} C | count={delta_result['count']}"
    )
    print(f"output: {output_path}")
    print("=======================================\n")


if __name__ == "__main__":
    main()

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_sst_file import (  # noqa: E402
    compare_reference_grid,
    coord_info,
    first_items,
    json_default,
)
from src.stv.data import _first_existing_var, _lat_coord, _lon_coord, _time_coord  # noqa: E402
from src.stv.utils import ensure_dir, load_config  # noqa: E402


def _empty_accumulator() -> Dict[str, Any]:
    return {
        "total_count": 0,
        "finite_count": 0,
        "nan_count": 0,
        "inf_count": 0,
        "value_sum": 0.0,
        "value_sumsq": 0.0,
        "value_min": np.inf,
        "value_max": -np.inf,
        "daily_finite_ratio_min": 1.0,
        "daily_finite_ratio_min_date": None,
        "daily_finite_ratio_max": 0.0,
        "daily_finite_ratio_max_date": None,
    }


def _update_accumulator(acc: Dict[str, Any], arr: np.ndarray, date: str) -> None:
    total = int(arr.size)
    finite = np.isfinite(arr)
    n_finite = int(finite.sum())
    acc["total_count"] += total
    acc["finite_count"] += n_finite
    acc["nan_count"] += int(np.isnan(arr).sum())
    acc["inf_count"] += int(np.isinf(arr).sum())
    ratio = float(n_finite / max(total, 1))
    if ratio < acc["daily_finite_ratio_min"]:
        acc["daily_finite_ratio_min"] = ratio
        acc["daily_finite_ratio_min_date"] = date
    if ratio > acc["daily_finite_ratio_max"]:
        acc["daily_finite_ratio_max"] = ratio
        acc["daily_finite_ratio_max_date"] = date
    if n_finite:
        valid = arr[finite]
        acc["value_min"] = min(acc["value_min"], float(valid.min()))
        acc["value_max"] = max(acc["value_max"], float(valid.max()))
        acc["value_sum"] += float(valid.sum())
        acc["value_sumsq"] += float(np.square(valid).sum())


def _finalize_accumulator(acc: Dict[str, Any]) -> Dict[str, Any]:
    finite_count = int(acc["finite_count"])
    total_count = int(acc["total_count"])
    mean = acc["value_sum"] / finite_count if finite_count else float("nan")
    variance = acc["value_sumsq"] / finite_count - mean * mean if finite_count else float("nan")
    std = float(np.sqrt(max(variance, 0.0))) if finite_count else float("nan")
    return {
        "total_values_checked": total_count,
        "finite_count": finite_count,
        "nan_count": int(acc["nan_count"]),
        "inf_count": int(acc["inf_count"]),
        "finite_ratio": float(finite_count / total_count) if total_count else 0.0,
        "nan_ratio": float(acc["nan_count"] / total_count) if total_count else 0.0,
        "inf_ratio": float(acc["inf_count"] / total_count) if total_count else 0.0,
        "min": None if not np.isfinite(acc["value_min"]) else float(acc["value_min"]),
        "max": None if not np.isfinite(acc["value_max"]) else float(acc["value_max"]),
        "mean": float(mean),
        "std": std,
        "daily_finite_ratio_min": float(acc["daily_finite_ratio_min"]),
        "daily_finite_ratio_min_date": acc["daily_finite_ratio_min_date"],
        "daily_finite_ratio_max": float(acc["daily_finite_ratio_max"]),
        "daily_finite_ratio_max_date": acc["daily_finite_ratio_max_date"],
    }


def select_sample_indices(indices: np.ndarray, sample_step: int, max_samples: Optional[int]) -> np.ndarray:
    sampled = indices[::sample_step]
    if max_samples is not None and max_samples > 0 and sampled.size > max_samples:
        positions = np.linspace(0, sampled.size - 1, num=max_samples)
        sampled = sampled[np.unique(np.rint(positions).astype(np.int64))]
    return sampled


def stream_wind_stats(
    u_da: xr.DataArray,
    v_da: xr.DataArray,
    time_name: str,
    indices: np.ndarray,
    times: pd.DatetimeIndex,
    sample_step: int,
    max_samples: Optional[int],
) -> Dict[str, Any]:
    sampled_indices = select_sample_indices(indices, sample_step, max_samples)
    u_acc = _empty_accumulator()
    v_acc = _empty_accumulator()
    speed_acc = _empty_accumulator()
    joint_total = 0
    joint_finite = 0

    for idx in tqdm(sampled_indices, desc="check wind values"):
        date = str(times[int(idx)].date())
        u = u_da.isel({time_name: int(idx)}).values.astype(np.float64)
        v = v_da.isel({time_name: int(idx)}).values.astype(np.float64)
        _update_accumulator(u_acc, u, date)
        _update_accumulator(v_acc, v, date)
        joint = np.isfinite(u) & np.isfinite(v)
        joint_total += int(joint.size)
        joint_finite += int(joint.sum())
        speed = np.full(u.shape, np.nan, dtype=np.float64)
        speed[joint] = np.sqrt(u[joint] * u[joint] + v[joint] * v[joint])
        _update_accumulator(speed_acc, speed, date)

    return {
        "sample_step": int(sample_step),
        "max_samples": None if max_samples is None else int(max_samples),
        "sampled_time_steps": int(sampled_indices.size),
        "u10": _finalize_accumulator(u_acc),
        "v10": _finalize_accumulator(v_acc),
        "wind_speed": _finalize_accumulator(speed_acc),
        "joint_uv_finite_ratio": float(joint_finite / joint_total) if joint_total else 0.0,
    }


def time_report(times: pd.DatetimeIndex, selected: np.ndarray, start: pd.Timestamp, end: pd.Timestamp) -> Dict[str, Any]:
    normalized = pd.DatetimeIndex(times).normalize()
    full_expected = pd.date_range(start, end, freq="D")
    selected_dates = pd.DatetimeIndex(normalized[selected])
    unique_dates = pd.DatetimeIndex(selected_dates.unique()).sort_values()
    duplicated = selected_dates[selected_dates.duplicated()].unique()
    missing = full_expected.difference(unique_dates)
    extra = unique_dates.difference(full_expected)
    raw_diffs = np.diff(normalized.view("int64")) / (24 * 3600 * 1e9)
    selected_diffs = np.diff(unique_dates.view("int64")) / (24 * 3600 * 1e9) if len(unique_dates) > 1 else np.array([])
    return {
        "dataset_time_min": str(normalized.min().date()),
        "dataset_time_max": str(normalized.max().date()),
        "requested_start": str(start.date()),
        "requested_end": str(end.date()),
        "expected_daily_count": int(full_expected.size),
        "selected_time_steps": int(selected.size),
        "selected_unique_days": int(unique_dates.size),
        "coverage_ok": bool(missing.empty and selected.size > 0),
        "missing_days_count": int(missing.size),
        "missing_days_first": first_items(missing),
        "duplicate_days_count": int(duplicated.size),
        "duplicate_days_first": first_items(duplicated),
        "extra_days_inside_selection_count": int(extra.size),
        "extra_days_first": first_items(extra),
        "dataset_time_monotonic_increasing": bool(normalized.is_monotonic_increasing),
        "dataset_raw_min_step_days": float(np.nanmin(raw_diffs)) if raw_diffs.size else None,
        "dataset_raw_max_step_days": float(np.nanmax(raw_diffs)) if raw_diffs.size else None,
        "selected_min_step_days": float(np.nanmin(selected_diffs)) if selected_diffs.size else None,
        "selected_max_step_days": float(np.nanmax(selected_diffs)) if selected_diffs.size else None,
    }


def build_warnings(report: Dict[str, Any]) -> List[str]:
    warnings: List[str] = []
    time_info = report["time"]
    stats = report["value_stats"]
    grid = report.get("reference_grid")
    u_stats = stats["u10"]
    v_stats = stats["v10"]
    speed_stats = stats["wind_speed"]

    if not time_info["coverage_ok"]:
        warnings.append("Requested daily coverage is incomplete.")
    if time_info["duplicate_days_count"] > 0:
        warnings.append("Duplicate dates were found.")
    if not time_info["dataset_time_monotonic_increasing"]:
        warnings.append("Time coordinate is not monotonically increasing.")
    for name, item in [("u10", u_stats), ("v10", v_stats), ("wind_speed", speed_stats)]:
        if item["finite_count"] == 0:
            warnings.append(f"No finite {name} values were found in the selected period.")
        if item["inf_count"] > 0:
            warnings.append(f"Infinite values were found in {name}.")
    if stats["joint_uv_finite_ratio"] < 0.99:
        warnings.append(f"u10/v10 joint finite ratio is {stats['joint_uv_finite_ratio']:.4f}; check masks/fill values.")
    if speed_stats["max"] is not None and speed_stats["max"] > 100:
        warnings.append("Wind speed maximum is very high; check units or fill values.")
    if speed_stats["mean"] is not None and np.isfinite(speed_stats["mean"]) and speed_stats["mean"] > 30:
        warnings.append("Wind speed mean is high for 10m wind; check units.")
    if u_stats["min"] is not None and u_stats["max"] is not None and abs(u_stats["min"]) < 1e-8 and abs(u_stats["max"]) < 1e-8:
        warnings.append("u10 appears to be all zeros.")
    if v_stats["min"] is not None and v_stats["max"] is not None and abs(v_stats["min"]) < 1e-8 and abs(v_stats["max"]) < 1e-8:
        warnings.append("v10 appears to be all zeros.")
    if not report["component_alignment"]["same_dims"]:
        warnings.append("u10/v10 dimensions differ.")
    if not report["component_alignment"]["same_shape"]:
        warnings.append("u10/v10 shapes differ.")
    if grid:
        if grid.get("lat_size_match") is False or grid.get("lon_size_match") is False:
            warnings.append("Reference grid size does not match the checked wind file.")
        if grid.get("lat_allclose_after_orientation_normalization") is False:
            warnings.append("Latitude values differ from the reference grid.")
        if grid.get("lon_allclose") is False:
            warnings.append("Longitude values differ from the reference grid.")
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick quality check for a wind NetCDF file with u10/v10.")
    parser.add_argument("--wind-path", default=None, help="Path to the wind NetCDF file to check.")
    parser.add_argument("--config", default=None, help="Optional project config. Used for default variables and reference grid.")
    parser.add_argument("--u-var", default=None, help="u10 variable name. Defaults to config data.variables.u10 or common names.")
    parser.add_argument("--v-var", default=None, help="v10 variable name. Defaults to config data.variables.v10 or common names.")
    parser.add_argument("--start", default="1985-01-01")
    parser.add_argument("--end", default="2000-12-31")
    parser.add_argument("--sample-step", type=int, default=1, help="Check every Nth selected day for value statistics.")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum number of selected days to read for values.")
    parser.add_argument("--quick", action="store_true", help="Fast mode: full metadata/time check, sparse value sampling.")
    parser.add_argument("--reference-wind-path", default=None, help="Optional reference wind file for lat/lon grid comparison.")
    parser.add_argument("--reference-sst-path", default=None, help="Optional reference SST file for lat/lon grid comparison.")
    parser.add_argument("--output", default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    if args.quick:
        if args.sample_step == 1:
            args.sample_step = 30
        if args.max_samples is None:
            args.max_samples = 64
    if args.sample_step < 1:
        raise ValueError("--sample-step must be >= 1.")
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError("--max-samples must be >= 1 when provided.")

    cfg = load_config(args.config) if args.config else {}
    data_cfg = cfg.get("data", {})
    variables = data_cfg.get("variables", {})
    wind_path = args.wind_path or data_cfg.get("wind_path")
    if not wind_path:
        raise ValueError("Provide --wind-path or --config with data.wind_path.")

    u_candidates = [name for name in [args.u_var, variables.get("u10"), "u10", "10u", "u", "u_component_of_wind"] if name]
    v_candidates = [name for name in [args.v_var, variables.get("v10"), "v10", "10v", "v", "v_component_of_wind"] if name]

    reference_path = args.reference_wind_path or args.reference_sst_path
    reference_candidates: Sequence[str] = u_candidates
    if reference_path is None and args.config and args.wind_path and data_cfg.get("wind_path") != args.wind_path:
        reference_path = data_cfg.get("wind_path")
        reference_candidates = u_candidates
    elif args.reference_sst_path is not None and args.reference_wind_path is None:
        reference_candidates = [variables.get("sst", "sst"), "sst", "analysed_sst"]

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    if end < start:
        raise ValueError("--end must be >= --start.")

    ds = xr.open_dataset(wind_path)
    try:
        u_var = _first_existing_var(ds, u_candidates)
        v_var = _first_existing_var(ds, v_candidates)
        time_name = _time_coord(ds)
        lat_name = _lat_coord(ds)
        lon_name = _lon_coord(ds)
        u_da = ds[u_var]
        v_da = ds[v_var]
        if time_name not in u_da.dims:
            raise ValueError(f"Time coordinate {time_name!r} is not a dimension of variable {u_var!r}; dims={u_da.dims}")
        if time_name not in v_da.dims:
            raise ValueError(f"Time coordinate {time_name!r} is not a dimension of variable {v_var!r}; dims={v_da.dims}")
        if u_da.shape != v_da.shape:
            raise ValueError(f"u10/v10 shapes differ: {u_var}={u_da.shape}, {v_var}={v_da.shape}")

        times = pd.to_datetime(ds[time_name].values).normalize()
        selected = np.where((times >= start) & (times <= end))[0]
        if selected.size == 0:
            raise ValueError(f"No times found between {start.date()} and {end.date()} in {wind_path}.")

        report: Dict[str, Any] = {
            "path": str(wind_path),
            "variables": {
                "u10": u_var,
                "v10": v_var,
            },
            "variable_dims": {
                "u10": list(u_da.dims),
                "v10": list(v_da.dims),
            },
            "variable_shapes": {
                "u10": list(u_da.shape),
                "v10": list(v_da.shape),
            },
            "units": {
                "u10": str(u_da.attrs.get("units", "")),
                "v10": str(v_da.attrs.get("units", "")),
            },
            "component_alignment": {
                "same_dims": bool(u_da.dims == v_da.dims),
                "same_shape": bool(u_da.shape == v_da.shape),
            },
            "time_coord": time_name,
            "lat": coord_info(ds, lat_name),
            "lon": coord_info(ds, lon_name),
            "time": time_report(times, selected, start, end),
            "value_stats": stream_wind_stats(u_da, v_da, time_name, selected, times, args.sample_step, args.max_samples),
            "reference_grid": compare_reference_grid(ds, reference_path, reference_candidates),
        }
        report["warnings"] = build_warnings(report)

        if args.output:
            out_path = Path(args.output)
            ensure_dir(str(out_path.parent))
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False, default=json_default)
        else:
            out_path = None

        print("\n========== WIND FILE CHECK ==========")
        print(f"path: {report['path']}")
        print(
            "variables: "
            f"u10={report['variables']['u10']} dims={report['variable_dims']['u10']} shape={report['variable_shapes']['u10']} | "
            f"v10={report['variables']['v10']} dims={report['variable_dims']['v10']} shape={report['variable_shapes']['v10']}"
        )
        print(f"units: u10={report['units']['u10'] or '(missing)'}, v10={report['units']['v10'] or '(missing)'}")
        print(
            "time coverage: "
            f"{report['time']['dataset_time_min']} to {report['time']['dataset_time_max']} | "
            f"selected={report['time']['selected_time_steps']} expected={report['time']['expected_daily_count']}"
        )
        print(
            "missing/duplicates: "
            f"{report['time']['missing_days_count']} missing, "
            f"{report['time']['duplicate_days_count']} duplicate"
        )
        stats = report["value_stats"]
        for name in ("u10", "v10", "wind_speed"):
            item = stats[name]
            print(
                f"{name}: "
                f"finite={item['finite_ratio']:.4f}, nan={item['nan_ratio']:.4f}, inf={item['inf_ratio']:.4f}, "
                f"min={item['min']}, max={item['max']}, mean={item['mean']:.4f}, std={item['std']:.4f}"
            )
        print(f"joint u/v finite ratio: {stats['joint_uv_finite_ratio']:.4f}")
        if report["reference_grid"] is not None:
            grid = report["reference_grid"]
            print(
                "reference grid: "
                f"lat_match={grid.get('lat_allclose_after_orientation_normalization')}, "
                f"lon_match={grid.get('lon_allclose')}"
            )
        if report["warnings"]:
            print("warnings:")
            for item in report["warnings"]:
                print(f"  - {item}")
        else:
            print("warnings: none")
        if out_path is not None:
            print(f"json report: {out_path}")
        print("=====================================\n")
    finally:
        ds.close()


if __name__ == "__main__":
    main()

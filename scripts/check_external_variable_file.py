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

from scripts.check_sst_file import compare_reference_grid, coord_info, first_items, json_default  # noqa: E402
from src.stv.data import _first_existing_var, _lat_coord, _lon_coord, _time_coord  # noqa: E402
from src.stv.utils import ensure_dir, load_config  # noqa: E402


LEVEL_COORD_CANDIDATES = ("pressure_level", "level", "isobaricInhPa", "isobaric", "plev")


def parse_list(text: Optional[str]) -> List[str]:
    if not text:
        return []
    return [item.strip() for item in text.split(",") if item.strip()]


def detect_default_variables(ds: xr.Dataset) -> List[str]:
    out = []
    for name, da in ds.data_vars.items():
        dims = set(da.dims)
        if _time_coord(ds) in dims and _lat_coord(ds) in dims and _lon_coord(ds) in dims:
            out.append(name)
    return out


def select_level_if_needed(da: xr.DataArray, level: Optional[float]) -> xr.DataArray:
    level_dim = None
    for name in LEVEL_COORD_CANDIDATES:
        if name in da.dims or name in da.coords:
            level_dim = name
            break
    if level_dim is not None and level is not None:
        return da.sel({level_dim: float(level)}, method="nearest")
    squeeze_dims = [dim for dim in da.dims if dim not in {_time_coord(da.to_dataset(name="tmp")), _lat_coord(da.to_dataset(name="tmp")), _lon_coord(da.to_dataset(name="tmp"))} and da.sizes.get(dim, 0) == 1]
    if squeeze_dims:
        return da.squeeze(squeeze_dims, drop=True)
    return da


def time_report(times: pd.DatetimeIndex, selected: np.ndarray, start: pd.Timestamp, end: pd.Timestamp) -> Dict[str, Any]:
    normalized = pd.DatetimeIndex(times).normalize()
    full_expected = pd.date_range(start, end, freq="D")
    selected_dates = pd.DatetimeIndex(normalized[selected])
    unique_dates = pd.DatetimeIndex(selected_dates.unique()).sort_values()
    duplicates = selected_dates[selected_dates.duplicated()].unique()
    missing = full_expected.difference(unique_dates)
    raw_diffs = np.diff(times.view("int64")) / (3600 * 1e9) if len(times) > 1 else np.array([])
    selected_diffs = np.diff(unique_dates.view("int64")) / (24 * 3600 * 1e9) if len(unique_dates) > 1 else np.array([])
    return {
        "dataset_time_min": str(pd.Timestamp(normalized.min()).date()) if len(normalized) else None,
        "dataset_time_max": str(pd.Timestamp(normalized.max()).date()) if len(normalized) else None,
        "requested_start": str(start.date()),
        "requested_end": str(end.date()),
        "expected_daily_count": int(full_expected.size),
        "selected_time_steps": int(selected.size),
        "selected_unique_days": int(unique_dates.size),
        "coverage_ok": bool(missing.empty and selected.size > 0),
        "missing_days_count": int(missing.size),
        "missing_days_first": first_items(missing),
        "duplicate_days_count_after_daily_normalization": int(duplicates.size),
        "duplicate_days_first": first_items(duplicates),
        "dataset_time_monotonic_increasing": bool(times.is_monotonic_increasing),
        "dataset_raw_min_step_hours": float(np.nanmin(raw_diffs)) if raw_diffs.size else None,
        "dataset_raw_max_step_hours": float(np.nanmax(raw_diffs)) if raw_diffs.size else None,
        "selected_min_step_days": float(np.nanmin(selected_diffs)) if selected_diffs.size else None,
        "selected_max_step_days": float(np.nanmax(selected_diffs)) if selected_diffs.size else None,
    }


def stream_stats(
    da: xr.DataArray,
    time_name: str,
    indices: np.ndarray,
    times: pd.DatetimeIndex,
    sample_step: int,
    max_samples: Optional[int],
    desc: str,
) -> Dict[str, Any]:
    sampled = indices[:: max(int(sample_step), 1)]
    if max_samples is not None and max_samples > 0 and sampled.size > max_samples:
        positions = np.linspace(0, sampled.size - 1, num=max_samples)
        sampled = sampled[np.unique(np.rint(positions).astype(np.int64))]

    total = 0
    finite = 0
    nan_count = 0
    inf_count = 0
    value_sum = 0.0
    value_sumsq = 0.0
    value_min = np.inf
    value_max = -np.inf
    daily_min = 1.0
    daily_min_date = None
    daily_max = 0.0
    daily_max_date = None
    for idx in tqdm(sampled, desc=desc):
        arr = da.isel({time_name: int(idx)}).values.astype(np.float64)
        valid = np.isfinite(arr)
        n_valid = int(valid.sum())
        total += int(arr.size)
        finite += n_valid
        nan_count += int(np.isnan(arr).sum())
        inf_count += int(np.isinf(arr).sum())
        ratio = float(n_valid / max(arr.size, 1))
        date = str(times[int(idx)].date())
        if ratio < daily_min:
            daily_min = ratio
            daily_min_date = date
        if ratio > daily_max:
            daily_max = ratio
            daily_max_date = date
        if n_valid:
            vals = arr[valid]
            value_min = min(value_min, float(vals.min()))
            value_max = max(value_max, float(vals.max()))
            value_sum += float(vals.sum())
            value_sumsq += float(np.square(vals).sum())

    mean = value_sum / finite if finite else float("nan")
    variance = value_sumsq / finite - mean * mean if finite else float("nan")
    return {
        "sample_step": int(sample_step),
        "max_samples": None if max_samples is None else int(max_samples),
        "sampled_time_steps": int(sampled.size),
        "total_values_checked": int(total),
        "finite_count": int(finite),
        "nan_count": int(nan_count),
        "inf_count": int(inf_count),
        "finite_ratio": float(finite / total) if total else 0.0,
        "nan_ratio": float(nan_count / total) if total else 0.0,
        "inf_ratio": float(inf_count / total) if total else 0.0,
        "min": None if not np.isfinite(value_min) else float(value_min),
        "max": None if not np.isfinite(value_max) else float(value_max),
        "mean": float(mean),
        "std": float(np.sqrt(max(variance, 0.0))) if finite else float("nan"),
        "daily_finite_ratio_min": float(daily_min),
        "daily_finite_ratio_min_date": daily_min_date,
        "daily_finite_ratio_max": float(daily_max),
        "daily_finite_ratio_max_date": daily_max_date,
    }


def build_warnings(report: Dict[str, Any]) -> List[str]:
    warnings = []
    time_info = report["time"]
    if not time_info["coverage_ok"]:
        warnings.append("Requested daily coverage is incomplete.")
    if time_info["duplicate_days_count_after_daily_normalization"] > 0:
        warnings.append("Multiple time steps map to the same day; use daily aggregation before training.")
    if not time_info["dataset_time_monotonic_increasing"]:
        warnings.append("Time coordinate is not monotonically increasing.")
    if time_info["selected_min_step_days"] not in (None, 1.0) or time_info["selected_max_step_days"] not in (None, 1.0):
        warnings.append("Selected unique days are not strictly daily.")
    grid = report.get("reference_grid")
    if grid:
        if grid.get("lat_size_match") is False or grid.get("lon_size_match") is False:
            warnings.append("Reference grid size does not match.")
        if grid.get("lat_allclose_after_orientation_normalization") is False:
            warnings.append("Latitude values differ from reference grid.")
        if grid.get("lon_allclose") is False:
            warnings.append("Longitude values differ from reference grid.")
    for name, item in report["variables"].items():
        stats = item["value_stats"]
        if stats["finite_count"] == 0:
            warnings.append(f"No finite values found for {name}.")
        if stats["inf_count"] > 0:
            warnings.append(f"Infinite values found for {name}.")
        units = str(item.get("units", "")).lower()
        if name.lower() in {"t2m", "d2m", "sst", "skt"} and "k" in units:
            warnings.append(f"{name} appears to be Kelvin; convert if you want Celsius diagnostics.")
        if name.lower() in {"msl", "sp"} and stats["mean"] is not None and stats["mean"] > 2000:
            warnings.append(f"{name} appears to be Pa; this is fine for normalized training, but hPa is easier to inspect.")
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a generic ERA5/external-variable NetCDF file.")
    parser.add_argument("--path", required=True, help="NetCDF path.")
    parser.add_argument("--vars", default=None, help="Comma-separated variables to check. Defaults to time/lat/lon 3D variables.")
    parser.add_argument("--level", type=float, default=None, help="Optional pressure level, e.g. 500 or 850.")
    parser.add_argument("--config", default=None, help="Optional STV config for reference SST grid.")
    parser.add_argument("--reference-path", default=None, help="Optional reference NetCDF path for grid comparison.")
    parser.add_argument("--reference-var", default=None, help="Reference variable name.")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--sample-step", type=int, default=30)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    ds = xr.open_dataset(args.path)
    try:
        time_name = _time_coord(ds)
        lat_name = _lat_coord(ds)
        lon_name = _lon_coord(ds)
        if lat_name is None or lon_name is None:
            raise KeyError("Dataset must provide latitude and longitude coordinates.")
        variables = parse_list(args.vars) or detect_default_variables(ds)
        if not variables:
            raise ValueError("No variables selected. Use --vars.")
        start = pd.Timestamp(args.start)
        end = pd.Timestamp(args.end)
        times = pd.DatetimeIndex(pd.to_datetime(ds[time_name].values))
        normalized = times.normalize()
        indices = np.where((normalized >= start) & (normalized <= end))[0]
        if indices.size == 0:
            raise ValueError(f"No time steps found between {start.date()} and {end.date()}.")

        sample_step = 30 if args.quick else max(int(args.sample_step), 1)
        max_samples = 64 if args.quick and args.max_samples is None else args.max_samples
        var_reports: Dict[str, Any] = {}
        for raw_name in variables:
            var = _first_existing_var(ds, [raw_name])
            da = select_level_if_needed(ds[var], args.level)
            dims = list(da.dims)
            if da.ndim != 3:
                raise ValueError(f"Variable {var} must be 3D after level selection/squeeze, got dims={dims}, shape={list(da.shape)}")
            var_reports[var] = {
                "dims": dims,
                "shape": list(da.shape),
                "units": da.attrs.get("units", ""),
                "long_name": da.attrs.get("long_name", da.attrs.get("standard_name", "")),
                "value_stats": stream_stats(
                    da,
                    time_name,
                    indices,
                    times,
                    sample_step,
                    max_samples,
                    desc=f"check {var} values",
                ),
            }

        reference_path = args.reference_path
        reference_var_candidates: Sequence[str] = [args.reference_var] if args.reference_var else ["sst", "ssta"]
        if args.config:
            cfg = load_config(args.config)
            reference_path = reference_path or cfg.get("data", {}).get("sst_path")
            reference_var_candidates = [cfg.get("data", {}).get("variables", {}).get("sst", "sst"), "sst", "ssta"]

        report = {
            "path": str(args.path),
            "time_coord": time_name,
            "lat": coord_info(ds, lat_name),
            "lon": coord_info(ds, lon_name),
            "time": time_report(times, indices, start, end),
            "variables": var_reports,
            "reference_grid": compare_reference_grid(ds, reference_path, reference_var_candidates) if reference_path else None,
        }
        report["warnings"] = build_warnings(report)

        if args.output:
            out_path = Path(args.output)
            ensure_dir(str(out_path.parent))
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, default=json_default)

        print("\n========== EXTERNAL VARIABLE FILE CHECK ==========")
        print(f"path: {args.path}")
        print(f"variables: {', '.join(var_reports.keys())}")
        print(
            "time coverage: "
            f"{report['time']['dataset_time_min']} to {report['time']['dataset_time_max']} | "
            f"selected_steps={report['time']['selected_time_steps']} "
            f"unique_days={report['time']['selected_unique_days']} "
            f"expected={report['time']['expected_daily_count']}"
        )
        for name, item in var_reports.items():
            stats = item["value_stats"]
            print(
                f"{name}: units={item['units']} finite={stats['finite_ratio']:.4f} "
                f"nan={stats['nan_ratio']:.4f} inf={stats['inf_ratio']:.4f} "
                f"min={stats['min']} max={stats['max']} mean={stats['mean']:.4f} std={stats['std']:.4f}"
            )
        if report["reference_grid"]:
            grid = report["reference_grid"]
            print(
                "reference grid: "
                f"lat_match={grid.get('lat_allclose_after_orientation_normalization')} "
                f"lon_match={grid.get('lon_allclose')}"
            )
        if report["warnings"]:
            print("warnings:")
            for warning in report["warnings"]:
                print(f"  - {warning}")
        else:
            print("warnings: none")
        if args.output:
            print(f"json report: {args.output}")
        print("================================================")
    finally:
        ds.close()


if __name__ == "__main__":
    main()

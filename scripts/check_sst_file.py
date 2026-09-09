import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import _first_existing_var, _lat_coord, _lon_coord, _time_coord  # noqa: E402
from src.stv.utils import ensure_dir, load_config  # noqa: E402


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return str(value)
    return str(value)


def first_items(values: Sequence[Any], limit: int = 20) -> List[str]:
    return [str(v) for v in list(values)[:limit]]


def coord_info(ds: xr.Dataset, coord_name: Optional[str]) -> Optional[Dict[str, Any]]:
    if coord_name is None:
        return None
    values = np.asarray(ds[coord_name].values)
    info: Dict[str, Any] = {
        "name": coord_name,
        "size": int(values.size),
        "min": float(np.nanmin(values)) if values.size else None,
        "max": float(np.nanmax(values)) if values.size else None,
    }
    if values.size > 1:
        diffs = np.diff(values.astype(np.float64))
        info.update(
            {
                "first": float(values[0]),
                "last": float(values[-1]),
                "monotonic_increasing": bool(np.all(diffs > 0)),
                "monotonic_decreasing": bool(np.all(diffs < 0)),
                "mean_step": float(np.nanmean(diffs)),
            }
        )
    return info


def normalized_lat(ds: xr.Dataset, lat_name: Optional[str]) -> Optional[np.ndarray]:
    if lat_name is None:
        return None
    lat = np.asarray(ds[lat_name].values, dtype=np.float64)
    if lat.size > 1 and lat[0] > lat[-1]:
        lat = lat[::-1]
    return lat


def normalized_lon(ds: xr.Dataset, lon_name: Optional[str]) -> Optional[np.ndarray]:
    if lon_name is None:
        return None
    return np.asarray(ds[lon_name].values, dtype=np.float64)


def compare_reference_grid(
    ds: xr.Dataset,
    ref_path: Optional[str],
    ref_var_candidates: Sequence[str],
) -> Optional[Dict[str, Any]]:
    if not ref_path:
        return None
    ref = xr.open_dataset(ref_path)
    try:
        ref_var = _first_existing_var(ref, ref_var_candidates)
        lat_name = _lat_coord(ds)
        lon_name = _lon_coord(ds)
        ref_lat_name = _lat_coord(ref)
        ref_lon_name = _lon_coord(ref)
        lat = normalized_lat(ds, lat_name)
        lon = normalized_lon(ds, lon_name)
        ref_lat = normalized_lat(ref, ref_lat_name)
        ref_lon = normalized_lon(ref, ref_lon_name)
        report: Dict[str, Any] = {
            "reference_path": str(ref_path),
            "reference_variable": ref_var,
            "reference_shape": list(ref[ref_var].shape),
            "lat_name": lat_name,
            "lon_name": lon_name,
            "reference_lat_name": ref_lat_name,
            "reference_lon_name": ref_lon_name,
        }
        if lat is not None and ref_lat is not None:
            report["lat_size_match"] = bool(lat.shape == ref_lat.shape)
            report["lat_allclose_after_orientation_normalization"] = bool(
                lat.shape == ref_lat.shape and np.allclose(lat, ref_lat, equal_nan=True)
            )
            if lat.shape == ref_lat.shape:
                report["lat_max_abs_diff"] = float(np.nanmax(np.abs(lat - ref_lat)))
        if lon is not None and ref_lon is not None:
            report["lon_size_match"] = bool(lon.shape == ref_lon.shape)
            report["lon_allclose"] = bool(lon.shape == ref_lon.shape and np.allclose(lon, ref_lon, equal_nan=True))
            if lon.shape == ref_lon.shape:
                report["lon_max_abs_diff"] = float(np.nanmax(np.abs(lon - ref_lon)))
        return report
    finally:
        ref.close()


def stream_value_stats(
    da: xr.DataArray,
    time_name: str,
    indices: np.ndarray,
    times: pd.DatetimeIndex,
    sample_step: int,
    max_samples: Optional[int],
) -> Dict[str, Any]:
    total_count = 0
    finite_count = 0
    nan_count = 0
    inf_count = 0
    value_sum = 0.0
    value_sumsq = 0.0
    value_min = np.inf
    value_max = -np.inf
    finite_ratio_min = 1.0
    finite_ratio_min_date = None
    finite_ratio_max = 0.0
    finite_ratio_max_date = None
    sampled_indices = indices[::sample_step]
    if max_samples is not None and max_samples > 0 and sampled_indices.size > max_samples:
        positions = np.linspace(0, sampled_indices.size - 1, num=max_samples)
        sampled_indices = sampled_indices[np.unique(np.rint(positions).astype(np.int64))]

    for idx in tqdm(sampled_indices, desc="check SST values"):
        arr = da.isel({time_name: int(idx)}).values.astype(np.float64)
        total_count += int(arr.size)
        finite = np.isfinite(arr)
        n_finite = int(finite.sum())
        finite_count += n_finite
        nan_count += int(np.isnan(arr).sum())
        inf_count += int(np.isinf(arr).sum())
        ratio = float(n_finite / max(arr.size, 1))
        if ratio < finite_ratio_min:
            finite_ratio_min = ratio
            finite_ratio_min_date = str(times[int(idx)].date())
        if ratio > finite_ratio_max:
            finite_ratio_max = ratio
            finite_ratio_max_date = str(times[int(idx)].date())
        if n_finite:
            valid = arr[finite]
            value_min = min(value_min, float(valid.min()))
            value_max = max(value_max, float(valid.max()))
            value_sum += float(valid.sum())
            value_sumsq += float(np.square(valid).sum())

    mean = value_sum / finite_count if finite_count else float("nan")
    variance = value_sumsq / finite_count - mean * mean if finite_count else float("nan")
    std = float(np.sqrt(max(variance, 0.0))) if finite_count else float("nan")
    return {
        "sample_step": int(sample_step),
        "max_samples": None if max_samples is None else int(max_samples),
        "sampled_time_steps": int(sampled_indices.size),
        "total_values_checked": int(total_count),
        "finite_count": int(finite_count),
        "nan_count": int(nan_count),
        "inf_count": int(inf_count),
        "finite_ratio": float(finite_count / total_count) if total_count else 0.0,
        "nan_ratio": float(nan_count / total_count) if total_count else 0.0,
        "inf_ratio": float(inf_count / total_count) if total_count else 0.0,
        "min": None if not np.isfinite(value_min) else float(value_min),
        "max": None if not np.isfinite(value_max) else float(value_max),
        "mean": float(mean),
        "std": std,
        "daily_finite_ratio_min": float(finite_ratio_min),
        "daily_finite_ratio_min_date": finite_ratio_min_date,
        "daily_finite_ratio_max": float(finite_ratio_max),
        "daily_finite_ratio_max_date": finite_ratio_max_date,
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


def build_warnings(report: Dict[str, Any], units: str) -> List[str]:
    warnings: List[str] = []
    time_info = report["time"]
    stats = report["value_stats"]
    grid = report.get("reference_grid")
    if not time_info["coverage_ok"]:
        warnings.append("Requested 1985-2000 daily coverage is incomplete.")
    if time_info["duplicate_days_count"] > 0:
        warnings.append("Duplicate dates were found.")
    if not time_info["dataset_time_monotonic_increasing"]:
        warnings.append("Time coordinate is not monotonically increasing.")
    if stats["finite_count"] == 0:
        warnings.append("No finite SST values were found in the selected period.")
    if stats["inf_count"] > 0:
        warnings.append("Infinite values were found.")
    if stats["mean"] is not None and np.isfinite(stats["mean"]):
        if stats["mean"] > 100 or units.lower() in {"k", "kelvin"}:
            warnings.append("SST appears to be Kelvin; current STV configs expect Celsius.")
        if stats["min"] is not None and stats["min"] < -10:
            warnings.append("SST minimum is very low for Celsius SST; check units/fill values.")
        if stats["max"] is not None and 60 < stats["max"] < 100:
            warnings.append("SST maximum is unusually high for Celsius SST.")
    if grid:
        if grid.get("lat_size_match") is False or grid.get("lon_size_match") is False:
            warnings.append("Reference grid size does not match the checked file.")
        if grid.get("lat_allclose_after_orientation_normalization") is False:
            warnings.append("Latitude values differ from the reference grid.")
        if grid.get("lon_allclose") is False:
            warnings.append("Longitude values differ from the reference grid.")
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick quality check for an SST NetCDF file.")
    parser.add_argument("--sst-path", default=None, help="Path to the SST NetCDF file to check.")
    parser.add_argument("--config", default=None, help="Optional project config. Used for default var and reference grid.")
    parser.add_argument("--var", default=None, help="SST variable name. Defaults to config data.variables.sst or common names.")
    parser.add_argument("--start", default="1985-01-01")
    parser.add_argument("--end", default="2000-12-31")
    parser.add_argument("--sample-step", type=int, default=1, help="Check every Nth selected day for value statistics.")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum number of selected days to read for values.")
    parser.add_argument("--quick", action="store_true", help="Fast mode: full metadata/time check, sparse value sampling.")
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
    sst_path = args.sst_path or data_cfg.get("sst_path")
    if not sst_path:
        raise ValueError("Provide --sst-path or --config with data.sst_path.")

    var_candidates = [name for name in [args.var, variables.get("sst"), "sst", "ssta", "analysed_sst"] if name]
    reference_path = args.reference_sst_path
    if reference_path is None and args.config and args.sst_path and data_cfg.get("sst_path") != args.sst_path:
        reference_path = data_cfg.get("sst_path")

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    if end < start:
        raise ValueError("--end must be >= --start.")

    ds = xr.open_dataset(sst_path)
    try:
        var = _first_existing_var(ds, var_candidates)
        time_name = _time_coord(ds)
        lat_name = _lat_coord(ds)
        lon_name = _lon_coord(ds)
        da = ds[var]
        if time_name not in da.dims:
            raise ValueError(f"Time coordinate {time_name!r} is not a dimension of variable {var!r}; dims={da.dims}")

        times = pd.to_datetime(ds[time_name].values).normalize()
        selected = np.where((times >= start) & (times <= end))[0]
        if selected.size == 0:
            raise ValueError(f"No times found between {start.date()} and {end.date()} in {sst_path}.")

        report: Dict[str, Any] = {
            "path": str(sst_path),
            "variable": var,
            "variable_dims": list(da.dims),
            "variable_shape": list(da.shape),
            "units": str(da.attrs.get("units", "")),
            "time_coord": time_name,
            "lat": coord_info(ds, lat_name),
            "lon": coord_info(ds, lon_name),
            "time": time_report(times, selected, start, end),
            "value_stats": stream_value_stats(da, time_name, selected, times, args.sample_step, args.max_samples),
            "reference_grid": compare_reference_grid(ds, reference_path, var_candidates),
        }
        report["warnings"] = build_warnings(report, report["units"])

        if args.output:
            out_path = Path(args.output)
            ensure_dir(str(out_path.parent))
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False, default=json_default)
        else:
            out_path = None

        print("\n========== SST FILE CHECK ==========")
        print(f"path: {report['path']}")
        print(f"variable: {report['variable']} dims={report['variable_dims']} shape={report['variable_shape']}")
        print(f"units: {report['units'] or '(missing)'}")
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
        print(
            "values: "
            f"finite={stats['finite_ratio']:.4f}, nan={stats['nan_ratio']:.4f}, inf={stats['inf_ratio']:.4f}, "
            f"min={stats['min']}, max={stats['max']}, mean={stats['mean']:.4f}, std={stats['std']:.4f}"
        )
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
        print("====================================\n")
    finally:
        ds.close()


if __name__ == "__main__":
    main()

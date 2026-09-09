import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import _first_existing_var, _lat_coord, _lon_coord, _time_coord  # noqa: E402
from src.stv.utils import ensure_dir  # noqa: E402


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    return str(value)


def sanitize_attrs(attrs: Dict[str, Any]) -> Dict[str, Any]:
    sanitized: Dict[str, Any] = {}
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, np.integer, np.floating)):
            sanitized[key] = value.item() if isinstance(value, (np.integer, np.floating)) else value
        elif isinstance(value, (bool, np.bool_)):
            sanitized[key] = str(bool(value)).lower()
        else:
            sanitized[key] = str(value)
    return sanitized


def normalize_time(da: xr.DataArray, time_name: str) -> xr.DataArray:
    times = pd.to_datetime(da[time_name].values).normalize()
    return da.assign_coords({time_name: times})


def select_time_range(
    da: xr.DataArray,
    time_name: str,
    start: Optional[str],
    end: Optional[str],
) -> xr.DataArray:
    if start is None and end is None:
        return da
    start_ts = pd.Timestamp(start) if start else pd.Timestamp.min
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.max
    times = pd.to_datetime(da[time_name].values).normalize()
    selected = np.where((times >= start_ts) & (times <= end_ts))[0]
    if selected.size == 0:
        raise ValueError(f"No time steps found between {start_ts.date()} and {end_ts.date()}.")
    return da.isel({time_name: selected})


def align_to_reference(
    source: xr.DataArray,
    source_ds: xr.Dataset,
    ref: xr.DataArray,
    ref_ds: xr.Dataset,
    source_time: str,
    ref_time: str,
) -> xr.DataArray:
    source_lat = _lat_coord(source_ds)
    source_lon = _lon_coord(source_ds)
    ref_lat = _lat_coord(ref_ds)
    ref_lon = _lon_coord(ref_ds)
    if source_lat is None or source_lon is None or ref_lat is None or ref_lon is None:
        raise KeyError("Both wind files must have latitude and longitude coordinates.")

    rename = {}
    if source_time != ref_time:
        rename[source_time] = ref_time
    if source_lat != ref_lat:
        rename[source_lat] = ref_lat
    if source_lon != ref_lon:
        rename[source_lon] = ref_lon
    if rename:
        source = source.rename(rename)
        source_lat = ref_lat
        source_lon = ref_lon
        source_time = ref_time

    ref_lat_values = np.asarray(ref_ds[ref_lat].values, dtype=np.float64)
    ref_lon_values = np.asarray(ref_ds[ref_lon].values, dtype=np.float64)
    lat_values = np.asarray(source[source_lat].values, dtype=np.float64)
    lon_values = np.asarray(source[source_lon].values, dtype=np.float64)

    if lat_values.shape != ref_lat_values.shape:
        raise ValueError(f"Latitude size mismatch: source={lat_values.shape}, reference={ref_lat_values.shape}.")
    if not np.allclose(lat_values, ref_lat_values, equal_nan=True):
        if np.allclose(lat_values[::-1], ref_lat_values, equal_nan=True):
            source = source.isel({source_lat: slice(None, None, -1)})
        else:
            max_diff = float(np.nanmax(np.abs(lat_values - ref_lat_values)))
            raise ValueError(f"Latitude values do not match reference grid; max_abs_diff={max_diff}.")

    if lon_values.shape != ref_lon_values.shape:
        raise ValueError(f"Longitude size mismatch: source={lon_values.shape}, reference={ref_lon_values.shape}.")
    if not np.allclose(lon_values, ref_lon_values, equal_nan=True):
        max_diff = float(np.nanmax(np.abs(lon_values - ref_lon_values)))
        raise ValueError(f"Longitude values do not match reference grid; max_abs_diff={max_diff}.")

    source = source.assign_coords({source_lat: ref_ds[ref_lat].values, source_lon: ref_ds[ref_lon].values})
    return source.transpose(ref_time, ref_lat, ref_lon)


def load_component(
    ds: xr.Dataset,
    var: str,
    time_name: str,
    start: Optional[str],
    end: Optional[str],
) -> xr.DataArray:
    da = normalize_time(ds[var], time_name)
    da = select_time_range(da, time_name, start, end)
    return da.astype("float32")


def time_summary(times: Sequence[Any]) -> Dict[str, Any]:
    idx = pd.DatetimeIndex(pd.to_datetime(times)).normalize()
    unique = pd.DatetimeIndex(idx.unique()).sort_values()
    duplicates = idx[idx.duplicated()].unique()
    diffs = np.diff(unique.view("int64")) / (24 * 3600 * 1e9) if len(unique) > 1 else np.array([])
    expected = pd.date_range(unique.min(), unique.max(), freq="D") if len(unique) else pd.DatetimeIndex([])
    missing = expected.difference(unique)
    return {
        "start": str(unique.min().date()) if len(unique) else None,
        "end": str(unique.max().date()) if len(unique) else None,
        "time_steps": int(len(idx)),
        "unique_days": int(len(unique)),
        "duplicate_days": int(len(duplicates)),
        "missing_days": int(len(missing)),
        "min_step_days": float(np.nanmin(diffs)) if diffs.size else None,
        "max_step_days": float(np.nanmax(diffs)) if diffs.size else None,
        "continuous_daily": bool(len(missing) == 0 and (not diffs.size or (np.nanmin(diffs) == 1.0 and np.nanmax(diffs) == 1.0))),
        "missing_days_first": [str(v.date()) for v in list(missing[:20])],
    }


def sampled_stats(u: xr.DataArray, v: xr.DataArray, time_name: str, max_samples: int) -> Dict[str, Any]:
    total_time = int(u.sizes[time_name])
    if total_time == 0:
        raise ValueError("Cannot compute stats for empty wind arrays.")
    sample_count = min(max_samples, total_time)
    positions = np.unique(np.rint(np.linspace(0, total_time - 1, sample_count)).astype(np.int64))
    accum = {
        "u10": _stats_accumulator(),
        "v10": _stats_accumulator(),
        "wind_speed": _stats_accumulator(),
    }
    joint_total = 0
    joint_finite = 0
    for pos in positions:
        u_arr = u.isel({time_name: int(pos)}).values.astype(np.float64)
        v_arr = v.isel({time_name: int(pos)}).values.astype(np.float64)
        _update_stats(accum["u10"], u_arr)
        _update_stats(accum["v10"], v_arr)
        joint = np.isfinite(u_arr) & np.isfinite(v_arr)
        joint_total += int(joint.size)
        joint_finite += int(joint.sum())
        speed = np.full(u_arr.shape, np.nan, dtype=np.float64)
        speed[joint] = np.sqrt(u_arr[joint] * u_arr[joint] + v_arr[joint] * v_arr[joint])
        _update_stats(accum["wind_speed"], speed)
    return {
        "sampled_time_steps": int(len(positions)),
        "u10": _finalize_stats(accum["u10"]),
        "v10": _finalize_stats(accum["v10"]),
        "wind_speed": _finalize_stats(accum["wind_speed"]),
        "joint_uv_finite_ratio": float(joint_finite / joint_total) if joint_total else 0.0,
    }


def _stats_accumulator() -> Dict[str, Any]:
    return {
        "total": 0,
        "finite": 0,
        "nan": 0,
        "inf": 0,
        "min": np.inf,
        "max": -np.inf,
        "sum": 0.0,
        "sumsq": 0.0,
    }


def _update_stats(acc: Dict[str, Any], arr: np.ndarray) -> None:
    finite = np.isfinite(arr)
    n_finite = int(finite.sum())
    acc["total"] += int(arr.size)
    acc["finite"] += n_finite
    acc["nan"] += int(np.isnan(arr).sum())
    acc["inf"] += int(np.isinf(arr).sum())
    if n_finite:
        valid = arr[finite]
        acc["min"] = min(acc["min"], float(valid.min()))
        acc["max"] = max(acc["max"], float(valid.max()))
        acc["sum"] += float(valid.sum())
        acc["sumsq"] += float(np.square(valid).sum())


def _finalize_stats(acc: Dict[str, Any]) -> Dict[str, Any]:
    finite = int(acc["finite"])
    total = int(acc["total"])
    mean = acc["sum"] / finite if finite else float("nan")
    variance = acc["sumsq"] / finite - mean * mean if finite else float("nan")
    return {
        "finite_ratio": float(finite / total) if total else 0.0,
        "nan_ratio": float(acc["nan"] / total) if total else 0.0,
        "inf_ratio": float(acc["inf"] / total) if total else 0.0,
        "min": None if not np.isfinite(acc["min"]) else float(acc["min"]),
        "max": None if not np.isfinite(acc["max"]) else float(acc["max"]),
        "mean": float(mean),
        "std": float(np.sqrt(max(variance, 0.0))) if finite else float("nan"),
    }


def units_match(early: xr.DataArray, current: xr.DataArray) -> bool:
    early_units = str(early.attrs.get("units", "")).strip().lower()
    current_units = str(current.attrs.get("units", "")).strip().lower()
    return bool(early_units and current_units and early_units == current_units)


def main() -> None:
    parser = argparse.ArgumentParser(description="Concatenate 1985-2000 wind with current wind into one daily u10/v10 NetCDF.")
    parser.add_argument("--early-wind", required=True, help="1985-2000 wind NetCDF.")
    parser.add_argument("--current-wind", required=True, help="Current 2001-2025 wind NetCDF.")
    parser.add_argument("--output", required=True, help="Output merged wind NetCDF path.")
    parser.add_argument("--early-u-var", default=None)
    parser.add_argument("--early-v-var", default=None)
    parser.add_argument("--current-u-var", default=None)
    parser.add_argument("--current-v-var", default=None)
    parser.add_argument("--output-u-var", default="u10")
    parser.add_argument("--output-v-var", default="v10")
    parser.add_argument("--early-start", default="1985-01-01")
    parser.add_argument("--early-end", default="2000-12-31")
    parser.add_argument("--current-start", default="2001-01-01")
    parser.add_argument("--current-end", default=None)
    parser.add_argument("--report", default=None, help="Optional JSON report path. Defaults to output .json.")
    parser.add_argument("--sample-stats", type=int, default=32, help="Number of days sampled for quick stats.")
    parser.add_argument("--no-compress", action="store_true", help="Disable NetCDF compression.")
    args = parser.parse_args()

    early_ds = xr.open_dataset(args.early_wind)
    current_ds = xr.open_dataset(args.current_wind)
    try:
        early_u_var = _first_existing_var(early_ds, [name for name in [args.early_u_var, "u10", "10u", "u"] if name])
        early_v_var = _first_existing_var(early_ds, [name for name in [args.early_v_var, "v10", "10v", "v"] if name])
        current_u_var = _first_existing_var(current_ds, [name for name in [args.current_u_var, "u10", "10u", "u"] if name])
        current_v_var = _first_existing_var(current_ds, [name for name in [args.current_v_var, "v10", "10v", "v"] if name])
        early_time = _time_coord(early_ds)
        current_time = _time_coord(current_ds)
        current_lat = _lat_coord(current_ds)
        current_lon = _lon_coord(current_ds)
        if current_lat is None or current_lon is None:
            raise KeyError("Current wind file must have latitude and longitude coordinates.")

        early_u = load_component(early_ds, early_u_var, early_time, args.early_start, args.early_end)
        early_v = load_component(early_ds, early_v_var, early_time, args.early_start, args.early_end)
        current_u = load_component(current_ds, current_u_var, current_time, args.current_start, args.current_end)
        current_v = load_component(current_ds, current_v_var, current_time, args.current_start, args.current_end)

        if early_u.shape != early_v.shape:
            raise ValueError(f"Early u/v shapes differ: {early_u.shape} vs {early_v.shape}.")
        if current_u.shape != current_v.shape:
            raise ValueError(f"Current u/v shapes differ: {current_u.shape} vs {current_v.shape}.")

        early_u = align_to_reference(early_u, early_ds, current_u, current_ds, early_time, current_time)
        early_v = align_to_reference(early_v, early_ds, current_v, current_ds, early_time, current_time)
        current_u = current_u.transpose(current_time, current_lat, current_lon).astype("float32")
        current_v = current_v.transpose(current_time, current_lat, current_lon).astype("float32")

        merged_u = xr.concat([early_u, current_u], dim=current_time, coords="minimal", compat="override").sortby(current_time)
        merged_v = xr.concat([early_v, current_v], dim=current_time, coords="minimal", compat="override").sortby(current_time)
        summary = time_summary(merged_u[current_time].values)
        if summary["duplicate_days"] > 0:
            raise ValueError(f"Merged wind has duplicate days; summary={summary}")
        if not summary["continuous_daily"]:
            raise ValueError(f"Merged wind is not daily-continuous; summary={summary}")
        if list(merged_u[current_time].values) != list(merged_v[current_time].values):
            raise ValueError("Merged u10/v10 time coordinates differ.")

        merged_u.name = args.output_u_var
        merged_v.name = args.output_v_var
        merged_u.attrs = sanitize_attrs(dict(current_u.attrs))
        merged_v.attrs = sanitize_attrs(dict(current_v.attrs))
        merged_u.attrs.update(
            {
                "long_name": "merged daily 10m u wind component",
                "units": str(current_u.attrs.get("units", early_u.attrs.get("units", "m s**-1"))),
                "early_source": str(args.early_wind),
                "current_source": str(args.current_wind),
                "early_source_variable": early_u_var,
                "current_source_variable": current_u_var,
            }
        )
        merged_v.attrs.update(
            {
                "long_name": "merged daily 10m v wind component",
                "units": str(current_v.attrs.get("units", early_v.attrs.get("units", "m s**-1"))),
                "early_source": str(args.early_wind),
                "current_source": str(args.current_wind),
                "early_source_variable": early_v_var,
                "current_source_variable": current_v_var,
            }
        )

        out_ds = xr.Dataset({args.output_u_var: merged_u, args.output_v_var: merged_v})
        out_ds.attrs = {
            "description": "Wind merged from early and current files.",
            "early_source": str(args.early_wind),
            "current_source": str(args.current_wind),
        }

        out_path = Path(args.output)
        ensure_dir(str(out_path.parent))
        encoding = None
        if not args.no_compress:
            encoding = {
                args.output_u_var: {"zlib": True, "complevel": 4, "dtype": "float32", "_FillValue": np.float32(np.nan)},
                args.output_v_var: {"zlib": True, "complevel": 4, "dtype": "float32", "_FillValue": np.float32(np.nan)},
            }
        out_ds.to_netcdf(out_path, encoding=encoding)

        report = {
            "output": str(out_path),
            "output_variables": {"u10": args.output_u_var, "v10": args.output_v_var},
            "early": {
                "path": str(args.early_wind),
                "u_var": early_u_var,
                "v_var": early_v_var,
                "u_units": str(early_ds[early_u_var].attrs.get("units", "")),
                "v_units": str(early_ds[early_v_var].attrs.get("units", "")),
                "selected_start": args.early_start,
                "selected_end": args.early_end,
                "shape_after_alignment": list(early_u.shape),
            },
            "current": {
                "path": str(args.current_wind),
                "u_var": current_u_var,
                "v_var": current_v_var,
                "u_units": str(current_ds[current_u_var].attrs.get("units", "")),
                "v_units": str(current_ds[current_v_var].attrs.get("units", "")),
                "selected_start": args.current_start,
                "selected_end": args.current_end,
                "shape": list(current_u.shape),
            },
            "unit_checks": {
                "u_units_match": units_match(early_ds[early_u_var], current_ds[current_u_var]),
                "v_units_match": units_match(early_ds[early_v_var], current_ds[current_v_var]),
            },
            "merged": {
                "shape": list(merged_u.shape),
                "time": summary,
                "sampled_stats": sampled_stats(merged_u, merged_v, current_time, args.sample_stats),
            },
        }
        report_path = Path(args.report) if args.report else out_path.with_suffix(".json")
        ensure_dir(str(report_path.parent))
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=json_default)

        print("\n========== EXTENDED WIND READY ==========")
        print(f"output: {out_path}")
        print(f"report: {report_path}")
        print(f"early vars: u={early_u_var}, v={early_v_var}")
        print(f"current vars: u={current_u_var}, v={current_v_var}")
        print(f"u units match: {report['unit_checks']['u_units_match']}")
        print(f"v units match: {report['unit_checks']['v_units_match']}")
        print(f"merged shape: {report['merged']['shape']}")
        print(
            "merged time: "
            f"{summary['start']} to {summary['end']} | "
            f"days={summary['time_steps']} | continuous_daily={summary['continuous_daily']}"
        )
        stats = report["merged"]["sampled_stats"]
        for name in ("u10", "v10", "wind_speed"):
            item = stats[name]
            print(
                f"{name} sample stats: "
                f"finite={item['finite_ratio']:.4f}, nan={item['nan_ratio']:.4f}, "
                f"min={item['min']}, max={item['max']}, mean={item['mean']:.4f}, std={item['std']:.4f}"
            )
        print(f"joint u/v finite ratio: {stats['joint_uv_finite_ratio']:.4f}")
        print("=========================================\n")
    finally:
        early_ds.close()
        current_ds.close()


if __name__ == "__main__":
    main()

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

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


def infer_kelvin(da: xr.DataArray, time_name: str, units: str) -> bool:
    units_l = units.strip().lower()
    if units_l in {"k", "kelvin"}:
        return True
    if units_l in {"c", "degc", "degree_celsius", "degrees_celsius", "celsius"}:
        return False
    sample = da.isel({time_name: 0}).values.astype(np.float64)
    return bool(np.nanmean(sample) > 100.0)


def maybe_to_celsius(
    da: xr.DataArray,
    time_name: str,
    mode: str,
) -> tuple[xr.DataArray, bool, str]:
    units = str(da.attrs.get("units", ""))
    mode = mode.lower()
    if mode not in {"auto", "kelvin", "celsius"}:
        raise ValueError("--early-units/--current-units must be auto, kelvin, or celsius.")
    convert = mode == "kelvin" or (mode == "auto" and infer_kelvin(da, time_name, units))
    da = da.astype("float32")
    if convert:
        da = da - np.float32(273.15)
    da.attrs = dict(da.attrs)
    da.attrs["units"] = "degC"
    da.attrs["converted_from_units"] = units or "unknown"
    return da, convert, units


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
        raise KeyError("Both SST files must have latitude and longitude coordinates.")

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
    source = source.transpose(ref_time, ref_lat, ref_lon)
    return source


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


def sampled_stats(da: xr.DataArray, time_name: str, max_samples: int) -> Dict[str, Any]:
    total_time = int(da.sizes[time_name])
    if total_time == 0:
        raise ValueError("Cannot compute stats for empty DataArray.")
    sample_count = min(max_samples, total_time)
    positions = np.unique(np.rint(np.linspace(0, total_time - 1, sample_count)).astype(np.int64))
    total = 0
    finite_count = 0
    nan_count = 0
    value_min = np.inf
    value_max = -np.inf
    value_sum = 0.0
    value_sumsq = 0.0
    for pos in positions:
        arr = da.isel({time_name: int(pos)}).values.astype(np.float64)
        finite = np.isfinite(arr)
        total += int(arr.size)
        finite_count += int(finite.sum())
        nan_count += int(np.isnan(arr).sum())
        if finite.any():
            valid = arr[finite]
            value_min = min(value_min, float(valid.min()))
            value_max = max(value_max, float(valid.max()))
            value_sum += float(valid.sum())
            value_sumsq += float(np.square(valid).sum())
    mean = value_sum / finite_count if finite_count else float("nan")
    variance = value_sumsq / finite_count - mean * mean if finite_count else float("nan")
    return {
        "sampled_time_steps": int(len(positions)),
        "finite_ratio": float(finite_count / total) if total else 0.0,
        "nan_ratio": float(nan_count / total) if total else 0.0,
        "min": None if not np.isfinite(value_min) else float(value_min),
        "max": None if not np.isfinite(value_max) else float(value_max),
        "mean": float(mean),
        "std": float(np.sqrt(max(variance, 0.0))) if finite_count else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert 1985-2000 SST to Celsius and concatenate with 2001-2025 SST.")
    parser.add_argument("--early-sst", required=True, help="1985-2000 SST NetCDF, usually Kelvin.")
    parser.add_argument("--current-sst", required=True, help="Current 2001-2025 Celsius SST NetCDF.")
    parser.add_argument("--output", required=True, help="Output merged Celsius NetCDF path.")
    parser.add_argument("--early-var", default=None)
    parser.add_argument("--current-var", default=None)
    parser.add_argument("--output-var", default="sst")
    parser.add_argument("--early-start", default="1985-01-01")
    parser.add_argument("--early-end", default="2000-12-31")
    parser.add_argument("--current-start", default="2001-01-01")
    parser.add_argument("--current-end", default=None)
    parser.add_argument("--early-units", default="auto", choices=["auto", "kelvin", "celsius"])
    parser.add_argument("--current-units", default="celsius", choices=["auto", "kelvin", "celsius"])
    parser.add_argument("--report", default=None, help="Optional JSON report path. Defaults to output .json.")
    parser.add_argument("--sample-stats", type=int, default=32, help="Number of days sampled for quick stats.")
    parser.add_argument("--no-compress", action="store_true", help="Disable NetCDF compression.")
    args = parser.parse_args()

    early_ds = xr.open_dataset(args.early_sst)
    current_ds = xr.open_dataset(args.current_sst)
    try:
        early_var = _first_existing_var(early_ds, [name for name in [args.early_var, "sst", "ssta", "analysed_sst"] if name])
        current_var = _first_existing_var(current_ds, [name for name in [args.current_var, "sst", "ssta"] if name])
        early_time = _time_coord(early_ds)
        current_time = _time_coord(current_ds)

        early = normalize_time(early_ds[early_var], early_time)
        current = normalize_time(current_ds[current_var], current_time)
        early = select_time_range(early, early_time, args.early_start, args.early_end)
        current = select_time_range(current, current_time, args.current_start, args.current_end)

        early, early_converted, early_units = maybe_to_celsius(early, early_time, args.early_units)
        current, current_converted, current_units = maybe_to_celsius(current, current_time, args.current_units)
        early = align_to_reference(early, early_ds, current, current_ds, early_time, current_time)
        current = current.transpose(current_time, _lat_coord(current_ds), _lon_coord(current_ds)).astype("float32")

        combined = xr.concat([early, current], dim=current_time, coords="minimal", compat="override")
        combined = combined.sortby(current_time)
        summary = time_summary(combined[current_time].values)
        if summary["duplicate_days"] > 0:
            raise ValueError(f"Merged SST has duplicate days; summary={summary}")
        if not summary["continuous_daily"]:
            raise ValueError(f"Merged SST is not daily-continuous; summary={summary}")

        combined.name = args.output_var
        combined.attrs = {
            "long_name": "merged daily sea surface temperature",
            "units": "degC",
            "early_source": str(args.early_sst),
            "current_source": str(args.current_sst),
            "early_source_units": early_units or "unknown",
            "current_source_units": current_units or "unknown",
            "early_converted_to_celsius": str(bool(early_converted)).lower(),
            "current_converted_to_celsius": str(bool(current_converted)).lower(),
        }
        out_ds = xr.Dataset({args.output_var: combined})
        out_ds.attrs = {
            "description": "SST merged from early and current files; values are Celsius.",
            "early_source": str(args.early_sst),
            "current_source": str(args.current_sst),
        }

        out_path = Path(args.output)
        ensure_dir(str(out_path.parent))
        encoding = None
        if not args.no_compress:
            encoding = {args.output_var: {"zlib": True, "complevel": 4, "dtype": "float32", "_FillValue": np.float32(np.nan)}}
        out_ds.to_netcdf(out_path, encoding=encoding)

        report = {
            "output": str(out_path),
            "output_variable": args.output_var,
            "early": {
                "path": str(args.early_sst),
                "variable": early_var,
                "units": early_units,
                "converted_to_celsius": bool(early_converted),
                "selected_start": args.early_start,
                "selected_end": args.early_end,
                "shape_after_alignment": list(early.shape),
            },
            "current": {
                "path": str(args.current_sst),
                "variable": current_var,
                "units": current_units,
                "converted_to_celsius": bool(current_converted),
                "selected_start": args.current_start,
                "selected_end": args.current_end,
                "shape": list(current.shape),
            },
            "merged": {
                "shape": list(combined.shape),
                "time": summary,
                "sampled_stats": sampled_stats(combined, current_time, args.sample_stats),
            },
        }
        report_path = Path(args.report) if args.report else out_path.with_suffix(".json")
        ensure_dir(str(report_path.parent))
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=json_default)

        print("\n========== EXTENDED SST READY ==========")
        print(f"output: {out_path}")
        print(f"report: {report_path}")
        print(f"early converted K->C: {early_converted}")
        print(f"current converted K->C: {current_converted}")
        print(f"merged shape: {report['merged']['shape']}")
        print(
            "merged time: "
            f"{summary['start']} to {summary['end']} | "
            f"days={summary['time_steps']} | continuous_daily={summary['continuous_daily']}"
        )
        stats = report["merged"]["sampled_stats"]
        print(
            "sample stats: "
            f"finite={stats['finite_ratio']:.4f}, nan={stats['nan_ratio']:.4f}, "
            f"min={stats['min']}, max={stats['max']}, mean={stats['mean']:.4f}, std={stats['std']:.4f}"
        )
        print("========================================\n")
    finally:
        early_ds.close()
        current_ds.close()


if __name__ == "__main__":
    main()

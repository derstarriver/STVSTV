import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import _first_existing_var, _lat_coord, _lon_coord, _time_coord  # noqa: E402
from src.stv.utils import ensure_dir  # noqa: E402


LEVEL_COORD_CANDIDATES = ("pressure_level", "level", "isobaricInhPa", "isobaric", "plev")


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def sanitize_attrs(attrs: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, np.integer, np.floating)):
            out[key] = value.item() if isinstance(value, (np.integer, np.floating)) else value
        elif isinstance(value, (bool, np.bool_)):
            out[key] = str(bool(value)).lower()
        else:
            out[key] = str(value)
    return out


def expand_inputs(patterns: Sequence[str]) -> List[str]:
    paths: List[str] = []
    for item in patterns:
        matches = sorted(glob.glob(item))
        if matches:
            paths.extend(matches)
        else:
            paths.append(item)
    unique = []
    seen = set()
    for path in paths:
        if path not in seen:
            unique.append(path)
            seen.add(path)
    return unique


def select_level_if_needed(da: xr.DataArray, level: Optional[float]) -> xr.DataArray:
    level_dim = None
    for name in LEVEL_COORD_CANDIDATES:
        if name in da.dims or name in da.coords:
            level_dim = name
            break
    if level_dim is not None and level is not None:
        return da.sel({level_dim: float(level)}, method="nearest")
    if level_dim is not None and da.sizes.get(level_dim) == 1:
        return da.squeeze(level_dim, drop=True)
    return da


def normalize_time(da: xr.DataArray, time_name: str) -> xr.DataArray:
    return da.assign_coords({time_name: pd.DatetimeIndex(pd.to_datetime(da[time_name].values))})


def aggregate_daily(da: xr.DataArray, time_name: str, mode: str) -> xr.DataArray:
    if mode == "none":
        da = da.assign_coords({time_name: pd.DatetimeIndex(pd.to_datetime(da[time_name].values)).normalize()})
        return da
    if mode == "mean":
        return da.resample({time_name: "1D"}).mean(skipna=True)
    if mode == "first":
        return da.resample({time_name: "1D"}).first(skipna=True)
    raise ValueError(f"Unsupported daily aggregation: {mode}")


def convert_units(da: xr.DataArray, conversion: str) -> xr.DataArray:
    conversion = conversion.lower()
    units = str(da.attrs.get("units", "")).strip()
    if conversion in {"none", ""}:
        return da
    if conversion == "kelvin_to_celsius":
        da = da - 273.15
        da.attrs.update({"units": "degC", "source_units": units, "conversion": conversion})
        return da
    if conversion == "pa_to_hpa":
        da = da / 100.0
        da.attrs.update({"units": "hPa", "source_units": units, "conversion": conversion})
        return da
    if conversion == "auto_temperature_celsius":
        if units.lower() in {"k", "kelvin"}:
            da = da - 273.15
            da.attrs.update({"units": "degC", "source_units": units, "conversion": conversion})
        return da
    raise ValueError(f"Unsupported conversion: {conversion}")


def orient_and_rename(
    da: xr.DataArray,
    ds: xr.Dataset,
    target_time: str,
    target_lat: str,
    target_lon: str,
    ref_lat_values: Optional[np.ndarray],
    ref_lon_values: Optional[np.ndarray],
) -> xr.DataArray:
    time_name = _time_coord(ds)
    lat_name = _lat_coord(ds)
    lon_name = _lon_coord(ds)
    if lat_name is None or lon_name is None:
        raise KeyError("Input file must provide latitude and longitude coordinates.")
    rename = {}
    if time_name != target_time:
        rename[time_name] = target_time
    if lat_name != target_lat:
        rename[lat_name] = target_lat
    if lon_name != target_lon:
        rename[lon_name] = target_lon
    if rename:
        da = da.rename(rename)
        time_name = target_time
        lat_name = target_lat
        lon_name = target_lon

    lat = np.asarray(da[lat_name].values, dtype=np.float64)
    lon = np.asarray(da[lon_name].values, dtype=np.float64)
    if len(lat) > 1 and lat[0] > lat[-1]:
        da = da.isel({lat_name: slice(None, None, -1)})
        lat = lat[::-1]
    if ref_lat_values is not None:
        ref_lat = np.asarray(ref_lat_values, dtype=np.float64)
        if lat.shape != ref_lat.shape or not np.allclose(lat, ref_lat, equal_nan=True):
            raise ValueError("Latitude grid does not match the reference grid after orientation normalization.")
        da = da.assign_coords({lat_name: ref_lat_values})
    if ref_lon_values is not None:
        ref_lon = np.asarray(ref_lon_values, dtype=np.float64)
        if lon.shape != ref_lon.shape or not np.allclose(lon, ref_lon, equal_nan=True):
            raise ValueError("Longitude grid does not match the reference grid.")
        da = da.assign_coords({lon_name: ref_lon_values})
    return da.transpose(time_name, lat_name, lon_name)


def time_summary(times: Sequence[Any]) -> Dict[str, Any]:
    idx = pd.DatetimeIndex(pd.to_datetime(times)).normalize()
    unique = pd.DatetimeIndex(idx.unique()).sort_values()
    duplicates = idx[idx.duplicated()].unique()
    expected = pd.date_range(unique.min(), unique.max(), freq="D") if len(unique) else pd.DatetimeIndex([])
    missing = expected.difference(unique)
    diffs = np.diff(unique.view("int64")) / (24 * 3600 * 1e9) if len(unique) > 1 else np.array([])
    return {
        "start": str(unique.min().date()) if len(unique) else None,
        "end": str(unique.max().date()) if len(unique) else None,
        "time_steps": int(len(idx)),
        "unique_days": int(len(unique)),
        "duplicate_days": int(len(duplicates)),
        "missing_days": int(len(missing)),
        "continuous_daily": bool(len(missing) == 0 and (not diffs.size or (np.nanmin(diffs) == 1.0 and np.nanmax(diffs) == 1.0))),
        "min_step_days": float(np.nanmin(diffs)) if diffs.size else None,
        "max_step_days": float(np.nanmax(diffs)) if diffs.size else None,
        "missing_days_first": [str(v.date()) for v in list(missing[:20])],
    }


def sampled_stats(da: xr.DataArray, time_name: str, max_samples: int) -> Dict[str, Any]:
    n = int(da.sizes[time_name])
    if n == 0:
        raise ValueError("Cannot compute stats for an empty variable.")
    positions = np.unique(np.rint(np.linspace(0, n - 1, min(max_samples, n))).astype(np.int64))
    total = 0
    finite = 0
    nan_count = 0
    inf_count = 0
    value_min = np.inf
    value_max = -np.inf
    value_sum = 0.0
    value_sumsq = 0.0
    for pos in positions:
        arr = da.isel({time_name: int(pos)}).values.astype(np.float64)
        valid = np.isfinite(arr)
        n_valid = int(valid.sum())
        total += int(arr.size)
        finite += n_valid
        nan_count += int(np.isnan(arr).sum())
        inf_count += int(np.isinf(arr).sum())
        if n_valid:
            vals = arr[valid]
            value_min = min(value_min, float(vals.min()))
            value_max = max(value_max, float(vals.max()))
            value_sum += float(vals.sum())
            value_sumsq += float(np.square(vals).sum())
    mean = value_sum / finite if finite else float("nan")
    variance = value_sumsq / finite - mean * mean if finite else float("nan")
    return {
        "sampled_time_steps": int(len(positions)),
        "finite_ratio": float(finite / total) if total else 0.0,
        "nan_ratio": float(nan_count / total) if total else 0.0,
        "inf_ratio": float(inf_count / total) if total else 0.0,
        "min": None if not np.isfinite(value_min) else float(value_min),
        "max": None if not np.isfinite(value_max) else float(value_max),
        "mean": float(mean),
        "std": float(np.sqrt(max(variance, 0.0))) if finite else float("nan"),
    }


def load_component(
    path: str,
    var_name: str,
    level: Optional[float],
    daily_aggregation: str,
    conversion: str,
    output_var: str,
    target_time: str,
    target_lat: str,
    target_lon: str,
    ref_lat_values: Optional[np.ndarray],
    ref_lon_values: Optional[np.ndarray],
) -> xr.DataArray:
    ds = xr.open_dataset(path)
    try:
        var = _first_existing_var(ds, [var_name])
        da = select_level_if_needed(ds[var], level)
        da = normalize_time(da, _time_coord(ds))
        da = da.sortby(_time_coord(ds))
        da = aggregate_daily(da, _time_coord(ds), daily_aggregation)
        da = convert_units(da.astype("float32"), conversion)
        da = orient_and_rename(da, ds, target_time, target_lat, target_lon, ref_lat_values, ref_lon_values)
        da.name = output_var
        da.attrs = sanitize_attrs(da.attrs)
        da.attrs["source_file"] = str(path)
        da.attrs["source_variable"] = str(var)
        if level is not None:
            da.attrs["selected_level"] = float(level)
        return da.load()
    finally:
        ds.close()


def drop_or_merge_duplicates(da: xr.DataArray, time_name: str, policy: str) -> xr.DataArray:
    times = pd.DatetimeIndex(pd.to_datetime(da[time_name].values)).normalize()
    da = da.assign_coords({time_name: times})
    if not times.has_duplicates:
        return da
    if policy == "error":
        duplicated = times[times.duplicated()].unique()
        raise ValueError(f"Duplicate days found after concatenation: {[str(v.date()) for v in duplicated[:20]]}")
    if policy == "first":
        _, first_indices = np.unique(times.values, return_index=True)
        return da.isel({time_name: np.sort(first_indices)})
    if policy == "mean":
        return da.groupby(time_name).mean(skipna=True)
    raise ValueError(f"Unsupported duplicate policy: {policy}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge yearly ERA5/external-variable NetCDF files into one daily STV-ready file.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input files or glob patterns.")
    parser.add_argument("--var", required=True, help="Input variable name.")
    parser.add_argument("--output-var", default=None, help="Output variable name. Defaults to --var.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--level", type=float, default=None, help="Optional pressure level, e.g. 500 or 850.")
    parser.add_argument("--daily-aggregation", choices=["mean", "first", "none"], default="mean")
    parser.add_argument("--convert", choices=["none", "kelvin_to_celsius", "pa_to_hpa", "auto_temperature_celsius"], default="none")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--reference-path", default="/home/gmm/zjj/gxy/DATA/SST85-25_celsius.nc")
    parser.add_argument("--reference-var", default="sst")
    parser.add_argument("--duplicate-policy", choices=["first", "mean", "error"], default="first")
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--stats-max-samples", type=int, default=64)
    args = parser.parse_args()

    input_paths = expand_inputs(args.inputs)
    if not input_paths:
        raise ValueError("No input files were found.")
    output_var = args.output_var or args.var

    ref = xr.open_dataset(args.reference_path) if args.reference_path else None
    try:
        if ref is not None:
            ref_lat_name = _lat_coord(ref)
            ref_lon_name = _lon_coord(ref)
            if ref_lat_name is None or ref_lon_name is None:
                raise KeyError("Reference file must provide latitude and longitude coordinates.")
            ref_lat = np.asarray(ref[ref_lat_name].values)
            ref_lon = np.asarray(ref[ref_lon_name].values)
            if len(ref_lat) > 1 and ref_lat[0] > ref_lat[-1]:
                ref_lat = ref_lat[::-1]
            target_time = _time_coord(ref)
            target_lat = ref_lat_name
            target_lon = ref_lon_name
        else:
            first = xr.open_dataset(input_paths[0])
            try:
                target_time = _time_coord(first)
                target_lat = _lat_coord(first) or "latitude"
                target_lon = _lon_coord(first) or "longitude"
                ref_lat = None
                ref_lon = None
            finally:
                first.close()

        pieces = [
            load_component(
                path=path,
                var_name=args.var,
                level=args.level,
                daily_aggregation=args.daily_aggregation,
                conversion=args.convert,
                output_var=output_var,
                target_time=target_time,
                target_lat=target_lat,
                target_lon=target_lon,
                ref_lat_values=ref_lat,
                ref_lon_values=ref_lon,
            )
            for path in input_paths
        ]
        merged = xr.concat(pieces, dim=target_time)
        merged = merged.sortby(target_time)
        merged = drop_or_merge_duplicates(merged, target_time, args.duplicate_policy)
        if args.start or args.end:
            start = pd.Timestamp(args.start) if args.start else pd.Timestamp(merged[target_time].values[0])
            end = pd.Timestamp(args.end) if args.end else pd.Timestamp(merged[target_time].values[-1])
            merged = merged.sel({target_time: slice(start, end)})

        out_ds = merged.to_dataset(name=output_var)
        out_ds[output_var].attrs = sanitize_attrs(out_ds[output_var].attrs)
        out_ds.attrs.update(
            sanitize_attrs(
                {
                    "created_by": "scripts/prepare_external_variable_collection.py",
                    "source_files": ";".join(input_paths),
                    "daily_aggregation": args.daily_aggregation,
                    "conversion": args.convert,
                    "duplicate_policy": args.duplicate_policy,
                }
            )
        )

        encoding = None
        if not args.no_compress:
            encoding = {output_var: {"zlib": True, "complevel": 4, "dtype": "float32"}}
        out_path = Path(args.output)
        ensure_dir(str(out_path.parent))
        out_ds.to_netcdf(out_path, encoding=encoding)

        report = {
            "inputs": input_paths,
            "output": str(out_path),
            "variable": output_var,
            "source_variable": args.var,
            "level": args.level,
            "daily_aggregation": args.daily_aggregation,
            "conversion": args.convert,
            "time": time_summary(out_ds[target_time].values),
            "shape": list(out_ds[output_var].shape),
            "dims": list(out_ds[output_var].dims),
            "units": out_ds[output_var].attrs.get("units", ""),
            "sample_stats": sampled_stats(out_ds[output_var], target_time, args.stats_max_samples),
        }
        report_path = Path(args.report)
        ensure_dir(str(report_path.parent))
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=json_default)

        stats = report["sample_stats"]
        print("\n========== EXTERNAL VARIABLE READY ==========")
        print(f"output: {out_path}")
        print(f"report: {report_path}")
        print(f"variable: {output_var} units={report['units']}")
        print(
            f"merged shape: {report['shape']} | time: {report['time']['start']} to {report['time']['end']} "
            f"days={report['time']['unique_days']} continuous_daily={report['time']['continuous_daily']}"
        )
        print(
            f"sample stats: finite={stats['finite_ratio']:.4f} nan={stats['nan_ratio']:.4f} "
            f"min={stats['min']} max={stats['max']} mean={stats['mean']:.4f} std={stats['std']:.4f}"
        )
        print("=============================================")
    finally:
        if ref is not None:
            ref.close()


if __name__ == "__main__":
    main()

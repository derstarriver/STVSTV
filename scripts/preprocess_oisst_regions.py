from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm


LAT_CANDIDATES = ("lat", "latitude")
LON_CANDIDATES = ("lon", "longitude")
TIME_CANDIDATES = ("time", "date")


@dataclass(frozen=True)
class RegionSpec:
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    expected_shape: Tuple[int, int]


@dataclass(frozen=True)
class RegionGrid:
    spec: RegionSpec
    lat_slice: slice
    lon_slice: slice
    lat: np.ndarray
    lon: np.ndarray


REGIONS: Dict[str, RegionSpec] = {
    "SCS": RegionSpec(
        name="SCS",
        lat_min=5.0,
        lat_max=25.0,
        lon_min=105.0,
        lon_max=125.0,
        expected_shape=(80, 80),
    ),
    "TWP": RegionSpec(
        name="TWP",
        lat_min=0.0,
        lat_max=20.0,
        lon_min=130.0,
        lon_max=180.0,
        expected_shape=(80, 200),
    ),
    "NWP": RegionSpec(
        name="NWP",
        lat_min=10.0,
        lat_max=50.0,
        lon_min=120.0,
        lon_max=180.0,
        expected_shape=(160, 240),
    ),
}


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


def find_name(ds: xr.Dataset, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        if name in ds.coords or name in ds.variables:
            return name
    return None


def normalize_dates(values: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(np.asarray(values).reshape(-1))).normalize()


def contiguous_slice(values: np.ndarray, lower: float, upper: float) -> slice:
    indices = np.flatnonzero((values >= lower) & (values < upper))
    if indices.size == 0:
        raise ValueError(f"No coordinates found in [{lower}, {upper}).")
    expected = np.arange(indices[0], indices[-1] + 1)
    if not np.array_equal(indices, expected):
        raise ValueError(f"Selected coordinates in [{lower}, {upper}) are not contiguous.")
    return slice(int(indices[0]), int(indices[-1]) + 1)


def build_region_grids(
    lat: np.ndarray,
    lon: np.ndarray,
    region_names: Sequence[str],
) -> Dict[str, RegionGrid]:
    grids: Dict[str, RegionGrid] = {}
    for name in region_names:
        spec = REGIONS[name]
        lat_slice = contiguous_slice(lat, spec.lat_min, spec.lat_max)
        lon_slice = contiguous_slice(lon, spec.lon_min, spec.lon_max)
        region_lat = lat[lat_slice].astype(np.float32, copy=True)
        region_lon = lon[lon_slice].astype(np.float32, copy=True)
        actual_shape = (int(region_lat.size), int(region_lon.size))
        if actual_shape != spec.expected_shape:
            raise ValueError(
                f"{name} grid shape is {actual_shape}, expected {spec.expected_shape}; "
                f"latitude range={region_lat[0]}..{region_lat[-1]}, "
                f"longitude range={region_lon[0]}..{region_lon[-1]}"
            )
        grids[name] = RegionGrid(
            spec=spec,
            lat_slice=lat_slice,
            lon_slice=lon_slice,
            lat=region_lat,
            lon=region_lon,
        )
    return grids


def extract_2d_sst(
    da: xr.DataArray,
    lat_name: str,
    lon_name: str,
    lat_slice: slice,
    lon_slice: slice,
) -> np.ndarray:
    field = da.isel({lat_name: lat_slice, lon_name: lon_slice})
    for dim in tuple(field.dims):
        if dim in {lat_name, lon_name}:
            continue
        if field.sizes[dim] != 1:
            raise ValueError(
                f"SST dimension {dim!r} has size {field.sizes[dim]}; expected a singleton dimension."
            )
        field = field.isel({dim: 0}, drop=True)
    if set(field.dims) != {lat_name, lon_name} or field.ndim != 2:
        raise ValueError(f"SST cannot be reduced to [lat, lon]; remaining dims={field.dims}")
    values = np.asarray(field.transpose(lat_name, lon_name).load().values, dtype=np.float32)
    return values


def source_path(root: Path, date: pd.Timestamp) -> Path:
    stamp = date.strftime("%Y%m%d")
    return root / date.strftime("%Y") / f"oisst-avhrr-v02r01.{stamp}.nc"


def period_label(dates: pd.DatetimeIndex) -> str:
    year = int(dates[0].year)
    full_year = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    if dates.equals(full_year):
        return str(year)
    return f"{dates[0].strftime('%Y%m%d')}_{dates[-1].strftime('%Y%m%d')}"


def output_path(output_root: Path, region_name: str, dates: pd.DatetimeIndex) -> Path:
    label = period_label(dates)
    return output_root / region_name / f"oisst_{region_name.lower()}_{label}.nc"


def validate_output(
    path: Path,
    dates: pd.DatetimeIndex,
    grid: RegionGrid,
    value_min: float,
    value_max: float,
    load_values: bool,
) -> Dict[str, Any]:
    with xr.open_dataset(path, decode_times=True, mask_and_scale=True, cache=False) as ds:
        required = {"sst", "ocean_mask", "time", "lat", "lon"}
        missing = sorted(required - set(ds.variables))
        if missing:
            raise ValueError(f"missing required variables/coordinates: {missing}")
        if ds["sst"].dims != ("time", "lat", "lon"):
            raise ValueError(f"sst dims are {ds['sst'].dims}, expected ('time', 'lat', 'lon')")
        if ds["ocean_mask"].dims != ("lat", "lon"):
            raise ValueError(f"ocean_mask dims are {ds['ocean_mask'].dims}, expected ('lat', 'lon')")
        expected_shape = (len(dates), *grid.spec.expected_shape)
        if ds["sst"].shape != expected_shape:
            raise ValueError(f"sst shape is {ds['sst'].shape}, expected {expected_shape}")

        actual_dates = normalize_dates(ds["time"].values)
        if not actual_dates.equals(dates):
            raise ValueError(
                f"time coordinate mismatch: actual={actual_dates[0]}..{actual_dates[-1]}, "
                f"expected={dates[0]}..{dates[-1]}"
            )
        lat = np.asarray(ds["lat"].values, dtype=np.float64)
        lon = np.asarray(ds["lon"].values, dtype=np.float64)
        if lat.shape != grid.lat.shape or not np.allclose(lat, grid.lat, atol=1e-6, rtol=0.0):
            raise ValueError("latitude coordinate does not match the selected source grid")
        if lon.shape != grid.lon.shape or not np.allclose(lon, grid.lon, atol=1e-6, rtol=0.0):
            raise ValueError("longitude coordinate does not match the selected source grid")
        units = str(ds["sst"].attrs.get("units", "")).strip().lower()
        if units not in {"c", "degc", "celsius", "degree_celsius", "degrees_celsius"}:
            raise ValueError(f"unexpected SST units: {ds['sst'].attrs.get('units', '')!r}")

        report: Dict[str, Any] = {
            "path": str(path),
            "region": grid.spec.name,
            "time_start": str(dates[0].date()),
            "time_end": str(dates[-1].date()),
            "days": int(len(dates)),
            "shape": list(expected_shape),
            "lat_first": float(lat[0]),
            "lat_last": float(lat[-1]),
            "lon_first": float(lon[0]),
            "lon_last": float(lon[-1]),
            "units": str(ds["sst"].attrs.get("units", "")),
            "file_size_bytes": int(path.stat().st_size),
            "values_checked": bool(load_values),
            "finite_ratio": None,
            "sst_min": None,
            "sst_max": None,
            "sst_mean": None,
            "mask_matches_sst": None,
        }
        if load_values:
            values = np.asarray(ds["sst"].load().values)
            mask = np.asarray(ds["ocean_mask"].load().values, dtype=bool)
            finite = np.isfinite(values)
            finite_count = int(finite.sum())
            if finite_count == 0:
                raise ValueError("output SST contains no finite values")
            valid = values[finite].astype(np.float64, copy=False)
            sst_min = float(valid.min())
            sst_max = float(valid.max())
            if sst_min < value_min or sst_max > value_max:
                raise ValueError(
                    f"output SST range [{sst_min}, {sst_max}] is outside "
                    f"[{value_min}, {value_max}] degC"
                )
            mask_matches = bool(np.all(finite == mask[None, :, :]))
            if not mask_matches:
                raise ValueError("finite SST mask changes over time or differs from ocean_mask")
            report.update(
                {
                    "finite_ratio": float(finite_count / values.size),
                    "sst_min": sst_min,
                    "sst_max": sst_max,
                    "sst_mean": float(valid.mean()),
                    "mask_matches_sst": mask_matches,
                }
            )
        return report


def write_region_file(
    path: Path,
    dates: pd.DatetimeIndex,
    grid: RegionGrid,
    values: np.ndarray,
    source_root: Path,
    compression_level: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part_path = path.with_suffix(path.suffix + ".part")
    if part_path.exists():
        part_path.unlink()

    ocean_mask = np.isfinite(values[0])
    if not np.all(np.isfinite(values) == ocean_mask[None, :, :]):
        raise ValueError(
            f"{grid.spec.name} finite SST mask changes within "
            f"{dates[0].date()}..{dates[-1].date()}."
        )

    ds = xr.Dataset(
        data_vars={
            "sst": (("time", "lat", "lon"), values),
            "ocean_mask": (("lat", "lon"), ocean_mask.astype(np.uint8)),
        },
        coords={
            "time": dates.values,
            "lat": grid.lat,
            "lon": grid.lon,
        },
        attrs={
            "description": "Daily NOAA OISST AVHRR v2.1 cropped for SST forecasting.",
            "source_root": str(source_root),
            "source_product": "NOAA OISST AVHRR v2.1",
            "region": grid.spec.name,
            "region_bounds": (
                f"lat [{grid.spec.lat_min}, {grid.spec.lat_max}), "
                f"lon [{grid.spec.lon_min}, {grid.spec.lon_max})"
            ),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    ds["sst"].attrs = {
        "long_name": "daily sea surface temperature",
        "units": "degC",
        "source_variable": "sst",
    }
    ds["ocean_mask"].attrs = {
        "long_name": "fixed finite-value ocean mask",
        "flag_values": np.array([0, 1], dtype=np.uint8),
        "flag_meanings": "invalid_or_land valid_ocean",
    }
    ds["lat"].attrs = {"standard_name": "latitude", "units": "degrees_north"}
    ds["lon"].attrs = {"standard_name": "longitude", "units": "degrees_east"}
    time_chunk = min(32, len(dates))
    encoding = {
        "sst": {
            "zlib": True,
            "complevel": compression_level,
            "shuffle": True,
            "dtype": "float32",
            "_FillValue": np.float32(np.nan),
            "chunksizes": (time_chunk, *grid.spec.expected_shape),
        },
        "ocean_mask": {
            "zlib": True,
            "complevel": compression_level,
            "shuffle": True,
            "dtype": "uint8",
            "chunksizes": grid.spec.expected_shape,
        },
    }
    try:
        ds.to_netcdf(part_path, engine="netcdf4", format="NETCDF4", encoding=encoding)
        os.replace(part_path, path)
    finally:
        ds.close()
        if part_path.exists():
            part_path.unlink()


def read_reference_grid(path: Path, sst_var: str) -> Tuple[str, str, str, np.ndarray, np.ndarray]:
    with xr.open_dataset(path, decode_times=True, mask_and_scale=True, cache=False) as ds:
        time_name = find_name(ds, TIME_CANDIDATES)
        lat_name = find_name(ds, LAT_CANDIDATES)
        lon_name = find_name(ds, LON_CANDIDATES)
        if time_name is None or lat_name is None or lon_name is None:
            raise KeyError(
                f"Could not find time/latitude/longitude coordinates in {path}; "
                f"available={list(ds.variables)}"
            )
        if sst_var not in ds.data_vars:
            raise KeyError(f"SST variable {sst_var!r} not found in {path}")
        lat = np.asarray(ds[lat_name].values, dtype=np.float64).reshape(-1)
        lon = np.asarray(ds[lon_name].values, dtype=np.float64).reshape(-1)
        if lat.size < 2 or lon.size < 2 or not np.all(np.diff(lat) > 0) or not np.all(np.diff(lon) > 0):
            raise ValueError("Source latitude and longitude must be strictly increasing.")
        return time_name, lat_name, lon_name, lat, lon


def process_period(
    raw_root: Path,
    output_root: Path,
    dates: pd.DatetimeIndex,
    region_names: Sequence[str],
    sst_var: str,
    overwrite: bool,
    compression_level: int,
    value_min: float,
    value_max: float,
) -> List[Dict[str, Any]]:
    paths = [source_path(raw_root, date) for date in dates]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        preview = "\n".join(missing[:20])
        raise FileNotFoundError(
            f"Missing {len(missing)} source files for {dates[0].year}. First missing files:\n{preview}"
        )

    time_name, lat_name, lon_name, source_lat, source_lon = read_reference_grid(paths[0], sst_var)
    grids = build_region_grids(source_lat, source_lon, region_names)
    pending: List[str] = []
    reports: List[Dict[str, Any]] = []
    for name in region_names:
        path = output_path(output_root, name, dates)
        if path.exists() and not overwrite:
            try:
                report = validate_output(
                    path=path,
                    dates=dates,
                    grid=grids[name],
                    value_min=value_min,
                    value_max=value_max,
                    load_values=True,
                )
            except Exception as exc:
                raise ValueError(
                    f"Existing output is invalid: {path}\n{type(exc).__name__}: {exc}\n"
                    "Move the invalid file aside or rerun with --overwrite."
                ) from exc
            report["action"] = "skipped_existing_valid"
            reports.append(report)
            print(f"SKIP {name} {period_label(dates)} | existing output is valid")
        else:
            pending.append(name)

    if not pending:
        return reports

    arrays = {
        name: np.full((len(dates), *grids[name].spec.expected_shape), np.nan, dtype=np.float32)
        for name in pending
    }
    source_units: Optional[str] = None
    description = f"extract {period_label(dates)}"
    for index, (date, path) in enumerate(tqdm(list(zip(dates, paths)), desc=description, unit="day")):
        with xr.open_dataset(path, decode_times=True, mask_and_scale=True, cache=False) as ds:
            if sst_var not in ds.data_vars:
                raise KeyError(f"SST variable {sst_var!r} not found in {path}")
            for name, expected_name in (
                ("time", time_name),
                ("latitude", lat_name),
                ("longitude", lon_name),
            ):
                if expected_name not in ds.variables:
                    raise KeyError(f"Expected {name} coordinate {expected_name!r} not found in {path}")
            internal_dates = normalize_dates(ds[time_name].values)
            expected_date = pd.DatetimeIndex([date]).normalize()
            if not internal_dates.equals(expected_date):
                raise ValueError(
                    f"Internal time mismatch in {path}: internal={list(internal_dates)}, "
                    f"expected={date.date()}"
                )
            lat = np.asarray(ds[lat_name].values, dtype=np.float64).reshape(-1)
            lon = np.asarray(ds[lon_name].values, dtype=np.float64).reshape(-1)
            if lat.shape != source_lat.shape or not np.allclose(lat, source_lat, atol=1e-6, rtol=0.0):
                raise ValueError(f"Latitude grid differs from the first source file: {path}")
            if lon.shape != source_lon.shape or not np.allclose(lon, source_lon, atol=1e-6, rtol=0.0):
                raise ValueError(f"Longitude grid differs from the first source file: {path}")

            units = str(ds[sst_var].attrs.get("units", ""))
            if source_units is None:
                source_units = units
            elif units != source_units:
                raise ValueError(
                    f"SST units changed in {path}: {units!r}, first source units={source_units!r}"
                )
            units_normalized = units.strip().lower()
            if units_normalized not in {
                "c",
                "degc",
                "celsius",
                "degree_celsius",
                "degrees_celsius",
            }:
                raise ValueError(f"Unexpected SST units in {path}: {units!r}")

            for name in pending:
                grid = grids[name]
                arrays[name][index] = extract_2d_sst(
                    da=ds[sst_var],
                    lat_name=lat_name,
                    lon_name=lon_name,
                    lat_slice=grid.lat_slice,
                    lon_slice=grid.lon_slice,
                )

    for name in pending:
        path = output_path(output_root, name, dates)
        values = arrays[name]
        finite = np.isfinite(values)
        if not finite.any():
            raise ValueError(f"{name} {period_label(dates)} contains no finite SST values.")
        valid = values[finite].astype(np.float64, copy=False)
        sst_min = float(valid.min())
        sst_max = float(valid.max())
        if sst_min < value_min or sst_max > value_max:
            raise ValueError(
                f"{name} {period_label(dates)} SST range [{sst_min}, {sst_max}] "
                f"is outside [{value_min}, {value_max}] degC."
            )
        write_region_file(
            path=path,
            dates=dates,
            grid=grids[name],
            values=values,
            source_root=raw_root,
            compression_level=compression_level,
        )
        report = validate_output(
            path=path,
            dates=dates,
            grid=grids[name],
            value_min=value_min,
            value_max=value_max,
            load_values=True,
        )
        report["action"] = "written_and_validated"
        reports.append(report)
        print(
            f"OK {name} {period_label(dates)} | shape={tuple(report['shape'])} | "
            f"SST=[{report['sst_min']:.3f}, {report['sst_max']:.3f}] | "
            f"{report['file_size_bytes'] / (1024 ** 2):.1f} MB"
        )
    return reports


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    fieldnames = [
        "region",
        "time_start",
        "time_end",
        "days",
        "shape",
        "lat_first",
        "lat_last",
        "lon_first",
        "lon_last",
        "units",
        "file_size_bytes",
        "values_checked",
        "finite_ratio",
        "sst_min",
        "sst_max",
        "sst_mean",
        "mask_matches_sst",
        "action",
        "path",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            output = dict(row)
            output["shape"] = "x".join(str(value) for value in row["shape"])
            writer.writerow(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop audited global daily NOAA OISST files into yearly SCS, TWP, and NWP datasets."
    )
    parser.add_argument("--raw-root", required=True, help="Root containing YYYY/OISST daily files.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--start-date", default="1982-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument(
        "--regions",
        nargs="+",
        choices=tuple(REGIONS),
        default=list(REGIONS),
        help="Regions to generate. Default: SCS TWP NWP.",
    )
    parser.add_argument("--sst-var", default="sst")
    parser.add_argument("--compression-level", type=int, default=4)
    parser.add_argument("--value-min", type=float, default=-5.0)
    parser.add_argument("--value-max", type=float, default=45.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 <= args.compression_level <= 9:
        raise ValueError("--compression-level must be between 0 and 9.")
    start = pd.Timestamp(args.start_date).normalize()
    end = pd.Timestamp(args.end_date).normalize()
    if end < start:
        raise ValueError("--end-date must be on or after --start-date.")
    raw_root = Path(args.raw_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw OISST root does not exist: {raw_root}")
    if output_root == raw_root or raw_root in output_root.parents:
        raise ValueError("--output-root must be outside --raw-root so the source archive stays immutable.")
    output_root.mkdir(parents=True, exist_ok=True)
    report_dir = output_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    all_dates = pd.date_range(start, end, freq="D")
    periods = [pd.DatetimeIndex(group) for _, group in pd.Series(all_dates, index=all_dates).groupby(all_dates.year)]
    region_names = list(dict.fromkeys(args.regions))
    print("NOAA OISST regional preprocessing")
    print(f"Raw root: {raw_root}")
    print(f"Output root: {output_root}")
    print(f"Date range: {start.date()} to {end.date()} | days={len(all_dates)}")
    print(f"Regions: {', '.join(region_names)}")
    for name in region_names:
        spec = REGIONS[name]
        print(
            f"  {name}: lat [{spec.lat_min}, {spec.lat_max}), "
            f"lon [{spec.lon_min}, {spec.lon_max}), shape={spec.expected_shape}"
        )

    reports: List[Dict[str, Any]] = []
    for index, dates in enumerate(periods, start=1):
        print(
            f"\n{index}/{len(periods)} period={period_label(dates)} "
            f"days={len(dates)}"
        )
        reports.extend(
            process_period(
                raw_root=raw_root,
                output_root=output_root,
                dates=dates,
                region_names=region_names,
                sst_var=args.sst_var,
                overwrite=args.overwrite,
                compression_level=args.compression_level,
                value_min=args.value_min,
                value_max=args.value_max,
            )
        )

    reports.sort(key=lambda row: (row["time_start"], row["region"]))
    csv_path = report_dir / "regional_files.csv"
    summary_path = report_dir / "summary.json"
    write_csv(csv_path, reports)
    action_counts: Dict[str, int] = {}
    for action in sorted({str(row["action"]) for row in reports}):
        action_counts[action] = sum(row["action"] == action for row in reports)
    summary = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(raw_root),
        "output_root": str(output_root),
        "date_start": str(start.date()),
        "date_end": str(end.date()),
        "days": int(len(all_dates)),
        "regions": region_names,
        "years_or_periods": int(len(periods)),
        "output_files": int(len(reports)),
        "action_counts": action_counts,
        "region_definitions": {
            name: {
                "lat_min_inclusive": REGIONS[name].lat_min,
                "lat_max_exclusive": REGIONS[name].lat_max,
                "lon_min_inclusive": REGIONS[name].lon_min,
                "lon_max_exclusive": REGIONS[name].lon_max,
                "expected_shape": list(REGIONS[name].expected_shape),
            }
            for name in region_names
        },
        "files": reports,
        "passed": True,
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, default=json_default)

    print("\n========== OISST REGIONS READY ==========")
    print("passed: True")
    print(f"days: {len(all_dates)}")
    print(f"output files: {len(reports)} | actions={action_counts}")
    print(f"summary: {summary_path}")
    print(f"file report: {csv_path}")
    print("=========================================\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

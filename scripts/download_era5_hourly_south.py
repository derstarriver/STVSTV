from __future__ import annotations

import argparse
import calendar
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr


DATASET = "reanalysis-era5-single-levels"
VARIABLES = (
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
)
EXPECTED_DATA_VARS = {
    "t2m": "2m_temperature",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
}
TIMES = tuple(f"{hour:02d}:00" for hour in range(24))
TIME_CANDIDATES = ("valid_time", "time", "date")
LAT_CANDIDATES = ("latitude", "lat")
LON_CANDIDATES = ("longitude", "lon")


@dataclass(frozen=True)
class DownloadPeriod:
    label: str
    save_year: int
    start: pd.Timestamp
    end: pd.Timestamp

    @property
    def date_range(self) -> str:
        return f"{self.start.strftime('%Y-%m-%d')}/{self.end.strftime('%Y-%m-%d')}"

    @property
    def expected_times(self) -> pd.DatetimeIndex:
        return pd.date_range(
            self.start,
            self.end + pd.Timedelta(hours=23),
            freq="h",
        )


def iter_months(start: pd.Timestamp, end: pd.Timestamp) -> Iterable[DownloadPeriod]:
    cursor = pd.Timestamp(start.year, start.month, 1)
    while cursor <= end:
        year = int(cursor.year)
        month = int(cursor.month)
        month_end = pd.Timestamp(year, month, calendar.monthrange(year, month)[1])
        period_start = max(start, cursor)
        period_end = min(end, month_end)
        yield DownloadPeriod(
            label=f"{year}{month:02d}",
            save_year=year,
            start=period_start,
            end=period_end,
        )
        cursor = pd.Timestamp(year + 1, 1, 1) if month == 12 else pd.Timestamp(year, month + 1, 1)


def iter_quarters(start: pd.Timestamp, end: pd.Timestamp) -> Iterable[DownloadPeriod]:
    quarter = (start.month - 1) // 3 + 1
    cursor = pd.Timestamp(start.year, (quarter - 1) * 3 + 1, 1)
    while cursor <= end:
        year = int(cursor.year)
        quarter = (int(cursor.month) - 1) // 3 + 1
        end_month = quarter * 3
        quarter_end = pd.Timestamp(year, end_month, calendar.monthrange(year, end_month)[1])
        period_start = max(start, cursor)
        period_end = min(end, quarter_end)
        yield DownloadPeriod(
            label=f"{year}Q{quarter}",
            save_year=year,
            start=period_start,
            end=period_end,
        )
        cursor = (
            pd.Timestamp(year + 1, 1, 1)
            if quarter == 4
            else pd.Timestamp(year, quarter * 3 + 1, 1)
        )


def iter_periods(start: pd.Timestamp, end: pd.Timestamp, group_by: str) -> Iterable[DownloadPeriod]:
    if group_by == "month":
        yield from iter_months(start, end)
    elif group_by == "quarter":
        yield from iter_quarters(start, end)
    else:
        raise ValueError(f"Unsupported group_by={group_by!r}")


def build_request(
    period: DownloadPeriod,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> Dict[str, Any]:
    return {
        "product_type": ["reanalysis"],
        "variable": list(VARIABLES),
        "date": period.date_range,
        "time": list(TIMES),
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": [lat_max, lon_min, lat_min, lon_max],
    }


def find_name(ds: xr.Dataset, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        if name in ds.coords or name in ds.variables:
            return name
    return None


def normalize_longitude(values: np.ndarray) -> np.ndarray:
    return np.mod(np.asarray(values, dtype=np.float64).reshape(-1), 360.0)


def validate_coordinate_range(
    values: np.ndarray,
    expected_min: float,
    expected_max: float,
    expected_step: float,
    name: str,
    tolerance: float = 1e-6,
) -> None:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size < 2:
        raise ValueError(f"{name} has fewer than two values")
    sorted_values = np.sort(values)
    if not np.isclose(sorted_values[0], expected_min, atol=tolerance, rtol=0.0):
        raise ValueError(f"{name} minimum is {sorted_values[0]}, expected {expected_min}")
    if not np.isclose(sorted_values[-1], expected_max, atol=tolerance, rtol=0.0):
        raise ValueError(f"{name} maximum is {sorted_values[-1]}, expected {expected_max}")
    if not np.allclose(np.diff(sorted_values), expected_step, atol=tolerance, rtol=0.0):
        raise ValueError(f"{name} spacing is not uniformly {expected_step} degree")


def validate_archive(
    path: Path,
    period: DownloadPeriod,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> Dict[str, Any]:
    if not path.is_file() or path.stat().st_size <= 1000:
        raise ValueError("NetCDF is missing or smaller than 1000 bytes")

    with xr.open_dataset(path, decode_times=True, mask_and_scale=True, cache=False) as ds:
        time_name = find_name(ds, TIME_CANDIDATES)
        lat_name = find_name(ds, LAT_CANDIDATES)
        lon_name = find_name(ds, LON_CANDIDATES)
        if time_name is None or lat_name is None or lon_name is None:
            raise KeyError(
                "Missing time/latitude/longitude coordinates; "
                f"available variables={list(ds.variables)}"
            )

        data_vars = set(ds.data_vars)
        missing_vars = set(EXPECTED_DATA_VARS) - data_vars
        if missing_vars:
            raise KeyError(
                f"Missing expected variables {sorted(missing_vars)}; "
                f"data variables={sorted(data_vars)}"
            )

        actual_times = pd.DatetimeIndex(
            pd.to_datetime(np.asarray(ds[time_name].values).reshape(-1))
        )
        expected_times = period.expected_times
        if not actual_times.equals(expected_times):
            actual_preview = (
                f"{actual_times[0]}..{actual_times[-1]} ({len(actual_times)} steps)"
                if len(actual_times)
                else "empty"
            )
            raise ValueError(
                f"Hourly time axis is {actual_preview}, expected "
                f"{expected_times[0]}..{expected_times[-1]} ({len(expected_times)} steps)"
            )

        lat = np.asarray(ds[lat_name].values, dtype=np.float64).reshape(-1)
        lon = normalize_longitude(ds[lon_name].values)
        validate_coordinate_range(lat, lat_min, lat_max, 0.25, "latitude")
        validate_coordinate_range(lon, lon_min, lon_max, 0.25, "longitude")

        variable_reports: Dict[str, Any] = {}
        for var in EXPECTED_DATA_VARS:
            da = ds[var]
            required_dims = {time_name, lat_name, lon_name}
            if not required_dims.issubset(da.dims):
                raise ValueError(
                    f"{var} dims are {da.dims}; required dimensions are {sorted(required_dims)}"
                )
            unexpected_dims = [dim for dim in da.dims if dim not in required_dims and da.sizes[dim] != 1]
            if unexpected_dims:
                raise ValueError(f"{var} has unexpected non-singleton dimensions: {unexpected_dims}")

            first = np.asarray(da.isel({time_name: 0}).load().values)
            last = np.asarray(da.isel({time_name: -1}).load().values)
            if not np.isfinite(first).any() or not np.isfinite(last).any():
                raise ValueError(f"{var} first or last hourly field has no finite values")
            variable_reports[var] = {
                "dims": list(da.dims),
                "shape": [int(value) for value in da.shape],
                "units": str(da.attrs.get("units", "")),
            }

        return {
            "path": str(path),
            "label": period.label,
            "bytes": int(path.stat().st_size),
            "start": str(actual_times[0]),
            "end": str(actual_times[-1]),
            "hours": int(len(actual_times)),
            "days": int(len(period.expected_times) // 24),
            "lat_size": int(lat.size),
            "lon_size": int(lon.size),
            "variables": variable_reports,
        }


def download_period(
    client: Any,
    save_root: Path,
    period: DownloadPeriod,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    retries: int,
    retry_sleep: float,
) -> bool:
    save_dir = save_root / str(period.save_year)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"era5_hourly_t2m_u10_v10_south_{period.label}.nc"
    part_path = save_path.with_suffix(save_path.suffix + ".part")

    if save_path.exists():
        try:
            report = validate_archive(
                save_path,
                period,
                lat_min=lat_min,
                lat_max=lat_max,
                lon_min=lon_min,
                lon_max=lon_max,
            )
            print(
                f"SKIP {period.label} | valid | {report['hours']} hours | "
                f"{report['bytes'] / 1024 / 1024:.1f} MB"
            )
            return True
        except Exception as exc:
            print(f"INVALID EXISTING {period.label}: {type(exc).__name__}: {exc}")
            print("Move the invalid file aside before rerunning this period.")
            return False

    request = build_request(period, lat_min, lat_max, lon_min, lon_max)
    for attempt in range(1, retries + 1):
        try:
            if part_path.exists():
                part_path.unlink()
            print(f"REQUEST {period.label} attempt={attempt}/{retries}")
            client.retrieve(DATASET, request, str(part_path))
            report = validate_archive(
                part_path,
                period,
                lat_min=lat_min,
                lat_max=lat_max,
                lon_min=lon_min,
                lon_max=lon_max,
            )
            os.replace(part_path, save_path)
            print(
                f"OK {period.label} | {report['days']} days | {report['hours']} hours | "
                f"grid={report['lat_size']}x{report['lon_size']} | "
                f"{save_path.stat().st_size / 1024 / 1024:.1f} MB"
            )
            return True
        except Exception as exc:
            print(f"ERROR {period.label} attempt={attempt}/{retries}: {type(exc).__name__}: {exc}")
            if part_path.exists():
                part_path.unlink()
            if attempt < retries:
                time.sleep(retry_sleep * attempt)
    return False


def write_failed_periods(save_root: Path, failed: Sequence[str], group_by: str) -> None:
    failed_path = save_root / f"failed_{group_by}s.txt"
    if not failed:
        if failed_path.exists():
            failed_path.unlink()
        print(f"\nAll {group_by} ERA5 hourly south files downloaded and validated successfully.")
        return
    failed_path.write_text("\n".join(failed) + "\n", encoding="utf-8")
    print(f"\nFailed {group_by}s: {len(failed)}")
    print(f"Failed list: {failed_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download 24-hour ERA5 t2m/u10/v10 for the missing southern APS band."
    )
    parser.add_argument("--save-root", required=True)
    parser.add_argument("--start-date", default="1993-01-01")
    parser.add_argument("--end-date", default="2019-12-31")
    parser.add_argument("--lat-min", type=float, default=-20.0)
    parser.add_argument("--lat-max", type=float, default=-0.25)
    parser.add_argument("--lon-min", type=float, default=100.0)
    parser.add_argument("--lon-max", type=float, default=180.0)
    parser.add_argument("--group-by", choices=("month", "quarter"), default="quarter")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=30.0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print request summaries without contacting CDS.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = pd.Timestamp(args.start_date).normalize()
    end = pd.Timestamp(args.end_date).normalize()
    if end < start:
        raise ValueError("--end-date must be on or after --start-date.")
    if not args.lat_min < args.lat_max:
        raise ValueError("--lat-min must be smaller than --lat-max.")
    if not args.lon_min < args.lon_max:
        raise ValueError("--lon-min must be smaller than --lon-max.")
    if args.lat_max > -0.25:
        raise ValueError(
            "The southern supplement must end at or south of -0.25 degree to avoid "
            "overlap with the existing 0..50N ERA5 archive."
        )
    if args.retries < 1:
        raise ValueError("--retries must be >= 1.")
    if args.retry_sleep < 0:
        raise ValueError("--retry-sleep must be >= 0.")

    save_root = Path(args.save_root).expanduser().resolve()
    periods = list(iter_periods(start, end, args.group_by))
    print("ERA5 hourly southern APS supplement")
    print(f"Dataset: {DATASET}")
    print(f"Date range: {start.date()} to {end.date()}")
    print(f"Region: {args.lat_min} to {args.lat_max} latitude, {args.lon_min}E to {args.lon_max}E")
    print(
        "Area request order North/West/South/East: "
        f"{[args.lat_max, args.lon_min, args.lat_min, args.lon_max]}"
    )
    print("Times: 00:00 to 23:00 UTC every day")
    print(f"Variables: {', '.join(VARIABLES)}")
    print(f"Group by: {args.group_by} | requests={len(periods)}")
    print(f"Save root: {save_root}")
    print("Requires ~/.cdsapirc and accepted ERA5 single-levels terms.")

    if args.dry_run:
        for index, period in enumerate(periods, start=1):
            print(
                f"{index}/{len(periods)} {period.label} | "
                f"{period.start.date()}..{period.end.date()} | "
                f"days={len(period.expected_times) // 24} | hours={len(period.expected_times)}"
            )
            if len(periods) == 1:
                print(
                    json.dumps(
                        build_request(
                            period,
                            lat_min=args.lat_min,
                            lat_max=args.lat_max,
                            lon_min=args.lon_min,
                            lon_max=args.lon_max,
                        ),
                        indent=2,
                        ensure_ascii=False,
                    )
                )
        print("\nDRY RUN complete; no CDS requests were submitted.")
        return

    try:
        import cdsapi
    except ImportError as exc:
        raise ImportError(
            "cdsapi is required for downloading. Install it with: pip install 'cdsapi>=0.7.7'"
        ) from exc

    save_root.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    failed: List[str] = []
    for index, period in enumerate(periods, start=1):
        print(f"\n{index}/{len(periods)} {period.label}")
        ok = download_period(
            client=client,
            save_root=save_root,
            period=period,
            lat_min=args.lat_min,
            lat_max=args.lat_max,
            lon_min=args.lon_min,
            lon_max=args.lon_max,
            retries=args.retries,
            retry_sleep=args.retry_sleep,
        )
        if not ok:
            failed.append(period.label)
    write_failed_periods(save_root, failed, args.group_by)


if __name__ == "__main__":
    main()

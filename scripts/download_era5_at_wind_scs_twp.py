from __future__ import annotations

import argparse
import calendar
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cdsapi
import pandas as pd


DATASET = "reanalysis-era5-single-levels"
VARIABLES = [
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]
TIMES = [f"{hour:02d}:00" for hour in range(24)]


@dataclass(frozen=True)
class DownloadPeriod:
    label: str
    save_year: int
    year: Optional[int] = None
    month: Optional[int] = None
    days: Optional[List[str]] = None
    date_range: Optional[str] = None


def iter_months(start_date: str, end_date: str) -> Iterable[DownloadPeriod]:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    month_start = pd.Timestamp(start.year, start.month, 1)
    while month_start <= end:
        year = int(month_start.year)
        month = int(month_start.month)
        last_day = calendar.monthrange(year, month)[1]
        days = []
        for day in range(1, last_day + 1):
            current = pd.Timestamp(year, month, day)
            if start <= current <= end:
                days.append(f"{day:02d}")
        if days:
            yield DownloadPeriod(
                label=f"{year}{month:02d}",
                save_year=year,
                year=year,
                month=month,
                days=days,
            )
        if month == 12:
            month_start = pd.Timestamp(year + 1, 1, 1)
        else:
            month_start = pd.Timestamp(year, month + 1, 1)


def iter_quarters(start_date: str, end_date: str) -> Iterable[DownloadPeriod]:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    quarter = (start.month - 1) // 3 + 1
    quarter_start = pd.Timestamp(start.year, 3 * (quarter - 1) + 1, 1)
    while quarter_start <= end:
        year = int(quarter_start.year)
        quarter = (int(quarter_start.month) - 1) // 3 + 1
        quarter_end_month = quarter * 3
        quarter_end_day = calendar.monthrange(year, quarter_end_month)[1]
        quarter_end = pd.Timestamp(year, quarter_end_month, quarter_end_day)
        period_start = max(start, quarter_start)
        period_end = min(end, quarter_end)
        yield DownloadPeriod(
            label=f"{year}Q{quarter}",
            save_year=year,
            date_range=f"{period_start.strftime('%Y-%m-%d')}/{period_end.strftime('%Y-%m-%d')}",
        )
        if quarter == 4:
            quarter_start = pd.Timestamp(year + 1, 1, 1)
        else:
            quarter_start = pd.Timestamp(year, quarter * 3 + 1, 1)


def iter_periods(start_date: str, end_date: str, group_by: str) -> Iterable[DownloadPeriod]:
    if group_by == "month":
        yield from iter_months(start_date, end_date)
    elif group_by == "quarter":
        yield from iter_quarters(start_date, end_date)
    else:
        raise ValueError(f"Unsupported group_by={group_by!r}")


def build_request(
    period: DownloadPeriod,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> dict:
    request = {
        "product_type": ["reanalysis"],
        "variable": VARIABLES,
        "time": TIMES,
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": [lat_max, lon_min, lat_min, lon_max],
    }
    if period.date_range is not None:
        request["date"] = period.date_range
    else:
        if period.year is None or period.month is None or period.days is None:
            raise ValueError(f"Month-style period is incomplete: {period}")
        request["year"] = [str(period.year)]
        request["month"] = [f"{period.month:02d}"]
        request["day"] = period.days
    return request


def download_period(
    client: cdsapi.Client,
    save_root: Path,
    period: DownloadPeriod,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    retries: int,
    retry_sleep: float,
) -> bool:
    save_dir = save_root / f"{period.save_year}"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"era5_t2m_u10_v10_{period.label}.nc"
    part_path = save_path.with_suffix(save_path.suffix + ".part")

    if save_path.exists() and save_path.stat().st_size > 1000:
        print(f"SKIP {period.label}")
        return True

    request = build_request(
        period=period,
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
    )

    for attempt in range(1, retries + 1):
        try:
            print(f"REQUEST {period.label} attempt={attempt}/{retries}")
            client.retrieve(DATASET, request, str(part_path))
            if part_path.exists() and part_path.stat().st_size > 1000:
                os.replace(part_path, save_path)
                print(f"OK {period.label} | {save_path.stat().st_size / 1024 / 1024:.1f} MB")
                return True
            print(f"INVALID {period.label}: empty or tiny file")
        except Exception as exc:
            print(f"ERROR {period.label} attempt={attempt}/{retries}: {exc}")

        if part_path.exists():
            part_path.unlink()
        if attempt < retries:
            time.sleep(retry_sleep * attempt)

    return False


def write_failed_periods(save_root: Path, failed: List[str], group_by: str) -> None:
    if not failed:
        print(f"\nAll {group_by} ERA5 files downloaded successfully.")
        return
    failed_path = save_root / f"failed_{group_by}s.txt"
    failed_path.write_text("\n".join(failed) + "\n", encoding="utf-8")
    print(f"\nFailed {group_by}s: {len(failed)}")
    print(f"Failed list: {failed_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download ERA5 t2m/u10/v10 hourly data covering SCS and TWP."
    )
    parser.add_argument("--start-date", default="1982-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--save-root", default=r"D:\ERA5_AT_WIND")
    parser.add_argument("--lat-min", type=float, default=0.0)
    parser.add_argument("--lat-max", type=float, default=50.0)
    parser.add_argument("--lon-min", type=float, default=100.0)
    parser.add_argument("--lon-max", type=float, default=180.0)
    parser.add_argument("--group-by", choices=["month", "quarter"], default="month")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=30.0)
    args = parser.parse_args()

    save_root = Path(args.save_root)
    periods = list(iter_periods(args.start_date, args.end_date, args.group_by))
    failed: List[str] = []

    print("ERA5 single-level hourly t2m/u10/v10 download")
    print(f"Date range: {args.start_date} to {args.end_date}")
    print(f"Region: {args.lat_min}N to {args.lat_max}N, {args.lon_min}E to {args.lon_max}E")
    print(f"Area request order: North/West/South/East = {[args.lat_max, args.lon_min, args.lat_min, args.lon_max]}")
    print(f"Save root: {save_root}")
    print(f"Group by: {args.group_by}")
    print(f"Requests: {len(periods)}")
    print("Requires a configured CDS API token in ~/.cdsapirc and accepted ERA5 terms.")

    client = cdsapi.Client()
    for index, period in enumerate(periods, start=1):
        print(f"{index}/{len(periods)} {period.label}")
        ok = download_period(
            client=client,
            save_root=save_root,
            period=period,
            lat_min=args.lat_min,
            lat_max=args.lat_max,
            lon_min=args.lon_min,
            lon_max=args.lon_max,
            retries=max(args.retries, 1),
            retry_sleep=max(args.retry_sleep, 0.0),
        )
        if not ok:
            failed.append(period.label)

    write_failed_periods(save_root, failed, args.group_by)


if __name__ == "__main__":
    main()

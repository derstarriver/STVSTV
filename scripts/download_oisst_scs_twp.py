from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Iterable, List

import pandas as pd
import requests


BASE_URL = (
    "https://www.ncei.noaa.gov/data/"
    "sea-surface-temperature-optimum-interpolation/"
    "v2.1/access/avhrr"
)
REQUEST_HEADERS = {
    "User-Agent": "STV-OISST-downloader/1.0"
}


def looks_like_netcdf(payload: bytes) -> bool:
    if payload.startswith(b"CDF"):
        return True
    if payload.startswith(b"\x89HDF\r\n\x1a\n"):
        return True
    return False


def iter_dates(start_date: str, end_date: str) -> Iterable[pd.Timestamp]:
    return pd.date_range(start_date, end_date, freq="D")


def download_day(
    date: pd.Timestamp,
    save_root: Path,
    retries: int,
    timeout: int,
    retry_sleep: float,
) -> bool:
    year = date.strftime("%Y")
    ym = date.strftime("%Y%m")
    ymd = date.strftime("%Y%m%d")
    filename = f"oisst-avhrr-v02r01.{ymd}.nc"

    save_dir = save_root / year
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / filename
    part_path = save_path.with_suffix(save_path.suffix + ".part")

    if save_path.exists() and save_path.stat().st_size > 1000:
        print(f"SKIP {ymd}")
        return True

    url = f"{BASE_URL}/{ym}/{filename}"

    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
            if response.status_code != 200:
                print(f"HTTP {response.status_code}: {ymd} attempt={attempt}/{retries}")
            else:
                content = response.content
                content_type = response.headers.get("Content-Type", "")
                if len(content) <= 1000 or not looks_like_netcdf(content[:16]):
                    print(
                        f"INVALID {ymd} attempt={attempt}/{retries} "
                        f"content_type={content_type!r} bytes={len(content)}"
                    )
                else:
                    with open(part_path, "wb") as f:
                        f.write(content)
                    os.replace(part_path, save_path)
                    print(f"OK {ymd} | {len(content) / 1024:.1f} KB")
                    return True
        except Exception as exc:
            print(f"ERROR {ymd} attempt={attempt}/{retries}: {exc}")

        if attempt < retries:
            time.sleep(retry_sleep * attempt)

    if part_path.exists():
        part_path.unlink()
    return False


def write_failed_dates(save_root: Path, failed: List[str]) -> None:
    if not failed:
        print("\nAll files downloaded successfully.")
        return

    failed_path = save_root / "failed_dates.txt"
    failed_path.write_text("\n".join(failed) + "\n", encoding="utf-8")
    print(f"\nFailed: {len(failed)}")
    print(f"Failed list: {failed_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download NOAA OISST daily global SST files."
    )
    parser.add_argument("--start-date", default="1982-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--save-root", default=r"D:\OISST")
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retry-sleep", type=float, default=3.0)
    args = parser.parse_args()

    save_root = Path(args.save_root)
    dates = list(iter_dates(args.start_date, args.end_date))
    failed: List[str] = []

    print("NOAA OISST AVHRR v2.1 global SST download")
    print(f"Date range: {args.start_date} to {args.end_date}")
    print(f"Save root: {save_root}")
    print("Source: NOAA static data archive, global daily files")
    print("Crop SCS/TWP/APS after download during preprocessing.")

    for index, date in enumerate(dates, start=1):
        print(f"{index}/{len(dates)} {date.strftime('%Y-%m-%d')}")
        ok = download_day(
            date=date,
            save_root=save_root,
            retries=max(args.retries, 1),
            timeout=max(args.timeout, 1),
            retry_sleep=max(args.retry_sleep, 0.0),
        )
        if not ok:
            failed.append(date.strftime("%Y-%m-%d"))

    write_failed_dates(save_root, failed)


if __name__ == "__main__":
    main()

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import _first_existing_var, _lat_coord, _lon_coord, _time_coord
from src.stv.utils import ensure_dir, load_config


def day_of_year_365(time: pd.Timestamp) -> Optional[int]:
    time = pd.Timestamp(time)
    if time.month == 2 and time.day == 29:
        return None
    doy = int(time.dayofyear)
    if time.is_leap_year and doy > 60:
        return doy - 1
    return doy


def smooth_daily_climatology(clim: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return clim.astype(np.float32)
    if window % 2 == 0:
        raise ValueError("climatology_smooth_window must be an odd integer.")
    radius = window // 2
    padded = np.concatenate([clim[-radius:], clim, clim[:radius]], axis=0)
    out = np.empty_like(clim, dtype=np.float32)
    for day in tqdm(range(365), desc="smooth climatology"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            out[day] = np.nanmean(padded[day : day + window], axis=0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--smooth-window", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    variables = data_cfg["variables"]
    out_path = Path(
        args.output
        or data_cfg.get("climatology_path")
        or Path(cfg["output_dir"]) / "climatology" / "sst_daily_climatology.nc"
    )
    report_path = out_path.with_suffix(".json")
    ensure_dir(str(out_path.parent))

    smooth_window = int(args.smooth_window or data_cfg.get("climatology_smooth_window", 31))
    if smooth_window < 1:
        raise ValueError("--smooth-window must be positive.")

    ds = xr.open_dataset(data_cfg["sst_path"])
    try:
        var = _first_existing_var(ds, [variables.get("sst", "sst"), "sst", "ssta"])
        time_name = _time_coord(ds)
        lat_name = _lat_coord(ds)
        lon_name = _lon_coord(ds)
        if lat_name is None or lon_name is None:
            raise KeyError("SST dataset must provide latitude/longitude coordinates.")

        times = pd.to_datetime(ds[time_name].values).normalize()
        clim_start = pd.Timestamp(data_cfg["train_start"]) - pd.Timedelta(days=int(data_cfg["input_len"]))
        clim_end = pd.Timestamp(data_cfg["train_end"])
        selected = np.where((times >= clim_start) & (times <= clim_end))[0]
        if selected.size == 0:
            raise ValueError("No SST samples found for climatology training period.")

        lat = ds[lat_name].values.astype(np.float32)
        lon = ds[lon_name].values.astype(np.float32)
        flip_lat = len(lat) > 1 and lat[0] > lat[-1]
        if flip_lat:
            lat = lat[::-1]

        height = int(ds.sizes[lat_name])
        width = int(ds.sizes[lon_name])
        sums = np.zeros((365, height, width), dtype=np.float64)
        counts = np.zeros((365, height, width), dtype=np.float64)
        day_counts = np.zeros(365, dtype=np.int64)

        for idx in tqdm(selected, desc="accumulate daily SST"):
            doy = day_of_year_365(times[idx])
            if doy is None:
                continue
            arr = ds[var].isel({time_name: int(idx)}).values.astype(np.float32)
            if flip_lat:
                arr = arr[::-1, :]
            valid = np.isfinite(arr)
            day = doy - 1
            sums[day][valid] += arr[valid].astype(np.float64)
            counts[day][valid] += 1.0
            day_counts[day] += 1

        clim = np.full_like(sums, np.nan, dtype=np.float32)
        np.divide(sums, counts, out=clim, where=counts > 0)
        clim = smooth_daily_climatology(clim, smooth_window)

        out_ds = xr.Dataset(
            {
                data_cfg.get("climatology_var", "sst_climatology"): (
                    ("dayofyear", lat_name, lon_name),
                    clim,
                    {
                        "long_name": "training-period smoothed daily SST climatology",
                        "units": "degC",
                    },
                )
            },
            coords={
                "dayofyear": np.arange(1, 366, dtype=np.int16),
                lat_name: lat,
                lon_name: lon,
            },
            attrs={
                "sst_source": str(data_cfg["sst_path"]),
                "sst_variable": str(var),
                "climatology_start": str(clim_start.date()),
                "climatology_end": str(clim_end.date()),
                "smooth_window_days": int(smooth_window),
                "calendar": "365_day_no_leap; Feb29 skipped during build and mapped to Feb28 during loading",
            },
        )
        out_ds.to_netcdf(out_path)

        finite = np.isfinite(clim)
        report = {
            "output": str(out_path),
            "source": str(data_cfg["sst_path"]),
            "variable": str(var),
            "train_period": {
                "start": str(clim_start.date()),
                "end": str(clim_end.date()),
                "selected_time_steps": int(selected.size),
            },
            "smooth_window_days": int(smooth_window),
            "shape": list(clim.shape),
            "finite_ratio": float(finite.mean()),
            "nan_ratio": float(1.0 - finite.mean()),
            "day_sample_count_min": int(day_counts.min()),
            "day_sample_count_max": int(day_counts.max()),
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print("\n========== SST 日气候态生成完成 ==========")
        print(f"输出 NetCDF: {out_path}")
        print(f"输出报告: {report_path}")
        print(f"climatology shape: {clim.shape}")
        print(f"finite ratio: {report['finite_ratio']:.4f}")
        print(f"day sample count: min={report['day_sample_count_min']} max={report['day_sample_count_max']}")
        print("=========================================\n")
    finally:
        ds.close()


if __name__ == "__main__":
    main()

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr
#生成海陆掩码
# python scripts/generate_ocean_mask.py --config configs/stvformer_dynamics.yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.utils import ensure_dir, load_config


TIME_CANDIDATES = ("time", "valid_time")
LAT_CANDIDATES = ("lat", "latitude")
LON_CANDIDATES = ("lon", "longitude")
SST_CANDIDATES = ("sst", "SST", "sea_surface_temperature")


def json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (np.datetime64,)):
        return str(value)
    return value


def first_existing(names: Sequence[str], valid_names: Sequence[str]) -> Optional[str]:
    valid = set(valid_names)
    for name in names:
        if name in valid:
            return name
    return None


def find_sst_var(ds: xr.Dataset, preferred: Optional[str]) -> str:
    candidates = [preferred] if preferred else []
    candidates.extend(name for name in SST_CANDIDATES if name not in candidates)
    var_name = first_existing(candidates, ds.data_vars)
    if var_name is None:
        raise ValueError(f"Cannot find SST variable. Tried: {candidates}. Available: {list(ds.data_vars)}")
    return var_name


def find_coord(ds: xr.Dataset, candidates: Sequence[str], coord_kind: str) -> str:
    name = first_existing(candidates, ds.coords)
    if name is None:
        raise ValueError(f"Cannot find {coord_kind} coordinate. Tried: {list(candidates)}. Available: {list(ds.coords)}")
    return name


def parse_date(value: Optional[str]) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    return pd.Timestamp(value)


def select_time_range(
    da: xr.DataArray,
    time_name: str,
    mode: str,
    train_start: Optional[str],
    train_end: Optional[str],
    start_date: Optional[str],
    end_date: Optional[str],
) -> Tuple[xr.DataArray, Dict[str, Any]]:
    if mode == "all":
        selected = da
        label = "all"
    elif mode == "train":
        if train_start is None or train_end is None:
            raise ValueError("mode=train requires data.train_start and data.train_end in config, or use --mode all.")
        selected = da.sel({time_name: slice(train_start, train_end)})
        label = "train"
    elif mode == "custom":
        start = parse_date(start_date)
        end = parse_date(end_date)
        if start is None or end is None:
            raise ValueError("mode=custom requires --start-date and --end-date.")
        selected = da.sel({time_name: slice(start, end)})
        label = "custom"
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    if selected.sizes.get(time_name, 0) <= 0:
        raise ValueError(f"No SST time steps selected for mode={mode}. Please check the date range.")

    times = pd.to_datetime(selected[time_name].values)
    info = {
        "mode": label,
        "time_name": time_name,
        "time_steps": int(selected.sizes[time_name]),
        "start": str(times[0]),
        "end": str(times[-1]),
    }
    return selected, info


def compute_valid_ratio(
    da: xr.DataArray,
    time_name: str,
    lat_name: str,
    lon_name: str,
    chunk_size: int,
) -> np.ndarray:
    ordered = da.transpose(time_name, lat_name, lon_name)
    time_len = int(ordered.sizes[time_name])
    lat_len = int(ordered.sizes[lat_name])
    lon_len = int(ordered.sizes[lon_name])

    valid_count = np.zeros((lat_len, lon_len), dtype=np.uint32)
    total_count = 0

    for start in range(0, time_len, chunk_size):
        end = min(start + chunk_size, time_len)
        block = ordered.isel({time_name: slice(start, end)}).values
        valid_count += np.isfinite(block).sum(axis=0).astype(np.uint32)
        total_count += int(end - start)
        print(f"processed {end}/{time_len} time steps", flush=True)

    if total_count <= 0:
        raise ValueError("No time steps were processed.")
    return valid_count.astype(np.float32) / float(total_count)


def build_output_dataset(
    valid_ratio: np.ndarray,
    ocean_mask: np.ndarray,
    lat_values: np.ndarray,
    lon_values: np.ndarray,
    lat_name: str,
    lon_name: str,
    attrs: Dict[str, Any],
) -> xr.Dataset:
    ds_out = xr.Dataset(
        data_vars={
            "ocean_mask": (
                (lat_name, lon_name),
                ocean_mask.astype(np.uint8),
                {
                    "long_name": "SST-derived ocean mask",
                    "description": "1 means stable valid ocean grid cell, 0 means land or frequently missing cell.",
                    "flag_values": "0, 1",
                    "flag_meanings": "land_or_missing ocean",
                },
            ),
            "sst_valid_ratio": (
                (lat_name, lon_name),
                valid_ratio.astype(np.float32),
                {
                    "long_name": "SST finite-value ratio",
                    "description": "Fraction of selected time steps with finite SST at each grid cell.",
                },
            ),
        },
        coords={
            lat_name: lat_values,
            lon_name: lon_values,
        },
        attrs=attrs,
    )
    return ds_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an ocean/land mask from SST valid-value frequency.")
    parser.add_argument("--config", default="configs/stvformer_dynamics.yaml")
    parser.add_argument("--sst-path", default=None, help="Override data.sst_path in config.")
    parser.add_argument("--sst-var", default=None, help="Override SST variable name.")
    parser.add_argument("--output", default=None, help="Output NetCDF path.")
    parser.add_argument("--threshold", type=float, default=0.8, help="Valid ratio threshold for ocean cells.")
    parser.add_argument("--mode", choices=["train", "all", "custom"], default="train")
    parser.add_argument("--start-date", default=None, help="Used only with --mode custom.")
    parser.add_argument("--end-date", default=None, help="Used only with --mode custom.")
    parser.add_argument("--chunk-size", type=int, default=128, help="Number of time steps loaded per block.")
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1.")
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive.")

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    var_cfg = data_cfg.get("variables", {})

    sst_path = args.sst_path or data_cfg["sst_path"]
    sst_var_hint = args.sst_var or var_cfg.get("sst")
    output_path = Path(args.output) if args.output else Path(cfg["output_dir"]) / "masks" / "sst_ocean_mask.nc"
    summary_path = output_path.with_suffix(".json")

    if not Path(sst_path).exists():
        raise FileNotFoundError(f"SST file does not exist: {sst_path}")

    print("Opening SST dataset...")
    ds = xr.open_dataset(sst_path)
    sst_var = find_sst_var(ds, sst_var_hint)
    time_name = find_coord(ds, TIME_CANDIDATES, "time")
    lat_name = find_coord(ds, LAT_CANDIDATES, "latitude")
    lon_name = find_coord(ds, LON_CANDIDATES, "longitude")

    sst = ds[sst_var]
    for dim_name in (time_name, lat_name, lon_name):
        if dim_name not in sst.dims:
            raise ValueError(f"SST variable {sst_var} does not contain required dimension: {dim_name}")

    selected_sst, time_info = select_time_range(
        sst,
        time_name=time_name,
        mode=args.mode,
        train_start=data_cfg.get("train_start"),
        train_end=data_cfg.get("train_end"),
        start_date=args.start_date,
        end_date=args.end_date,
    )

    print(f"SST file: {sst_path}")
    print(f"SST variable: {sst_var}")
    print(f"Selected time range: {time_info['start']} to {time_info['end']} ({time_info['time_steps']} steps)")
    print(f"Threshold: {args.threshold}")

    valid_ratio = compute_valid_ratio(
        selected_sst,
        time_name=time_name,
        lat_name=lat_name,
        lon_name=lon_name,
        chunk_size=args.chunk_size,
    )
    ocean_mask = valid_ratio >= args.threshold

    lat_values = ds[lat_name].values
    lon_values = ds[lon_name].values
    total_pixels = int(ocean_mask.size)
    ocean_pixels = int(ocean_mask.sum())
    land_or_missing_pixels = total_pixels - ocean_pixels
    ocean_ratio = float(ocean_pixels / max(total_pixels, 1))

    attrs = {
        "source_sst_path": str(sst_path),
        "source_sst_variable": sst_var,
        "threshold": float(args.threshold),
        "mode": args.mode,
        "selected_start": time_info["start"],
        "selected_end": time_info["end"],
        "selected_time_steps": time_info["time_steps"],
        "note": "Generated from finite SST frequency. Use ocean_mask=1 for stable ocean cells.",
    }
    ds_out = build_output_dataset(valid_ratio, ocean_mask, lat_values, lon_values, lat_name, lon_name, attrs)

    ensure_dir(str(output_path.parent))
    encoding = {
        "ocean_mask": {"zlib": True, "complevel": 4, "dtype": "uint8"},
        "sst_valid_ratio": {"zlib": True, "complevel": 4, "dtype": "float32"},
    }
    ds_out.to_netcdf(output_path, encoding=encoding)

    summary = {
        "config": args.config,
        "sst_path": str(sst_path),
        "sst_var": sst_var,
        "output_path": str(output_path),
        "threshold": float(args.threshold),
        "time": time_info,
        "lat_name": lat_name,
        "lon_name": lon_name,
        "shape": [int(ocean_mask.shape[0]), int(ocean_mask.shape[1])],
        "total_pixels": total_pixels,
        "ocean_pixels": ocean_pixels,
        "land_or_missing_pixels": land_or_missing_pixels,
        "ocean_ratio": ocean_ratio,
        "valid_ratio_min": float(np.nanmin(valid_ratio)),
        "valid_ratio_mean": float(np.nanmean(valid_ratio)),
        "valid_ratio_max": float(np.nanmax(valid_ratio)),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=json_safe)

    print("\n========== 海陆掩码生成完成 ==========")
    print(f"输出 NetCDF: {output_path}")
    print(f"输出报告: {summary_path}")
    print(f"mask shape: {ocean_mask.shape}")
    print(f"海洋格点: {ocean_pixels}/{total_pixels} ({ocean_ratio:.2%})")
    print(f"陆地或频繁缺测格点: {land_or_missing_pixels}/{total_pixels} ({1.0 - ocean_ratio:.2%})")
    print(
        "SST valid ratio: "
        f"min={summary['valid_ratio_min']:.4f}, "
        f"mean={summary['valid_ratio_mean']:.4f}, "
        f"max={summary['valid_ratio_max']:.4f}"
    )
    print("====================================\n")

    ds.close()


if __name__ == "__main__":
    main()

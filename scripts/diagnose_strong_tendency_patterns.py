from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import _first_existing_var, _lat_coord, _load_static_mask, _lon_coord, _time_coord  # noqa: E402
from src.stv.utils import ensure_dir, load_config  # noqa: E402

try:
    from scipy import ndimage as ndi
except Exception:  # pragma: no cover - scipy may be absent in small envs.
    ndi = None


EARTH_RADIUS_KM = 6371.0
EVENT_TYPES = ("strong_abs", "strong_warming", "strong_cooling")
SEASON_BY_MONTH = {
    12: "DJF",
    1: "DJF",
    2: "DJF",
    3: "MAM",
    4: "MAM",
    5: "MAM",
    6: "JJA",
    7: "JJA",
    8: "JJA",
    9: "SON",
    10: "SON",
    11: "SON",
}


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return str(value)
    return str(value)


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def normalized_coords(ds: xr.Dataset) -> Tuple[Optional[str], Optional[str], Optional[np.ndarray], Optional[np.ndarray]]:
    lat_name = _lat_coord(ds)
    lon_name = _lon_coord(ds)
    lat = None if lat_name is None else np.asarray(ds[lat_name].values, dtype=np.float64)
    lon = None if lon_name is None else np.asarray(ds[lon_name].values, dtype=np.float64)
    if lat is not None and lat.size > 1 and lat[0] > lat[-1]:
        lat = lat[::-1]
    return lat_name, lon_name, lat, lon


def normalize_dataarray(
    da: xr.DataArray,
    ds: xr.Dataset,
    time_name: str,
    lat_name: Optional[str],
    lon_name: Optional[str],
) -> xr.DataArray:
    dims = [time_name]
    if lat_name is not None and lat_name in da.dims:
        dims.append(lat_name)
    if lon_name is not None and lon_name in da.dims:
        dims.append(lon_name)
    if len(dims) == da.ndim:
        da = da.transpose(*dims)
    if lat_name is not None and lat_name in ds.coords:
        lat = np.asarray(ds[lat_name].values)
        if lat.size > 1 and lat[0] > lat[-1]:
            da = da.isel({lat_name: slice(None, None, -1)})
    return da


def build_sample_indices(
    times: pd.DatetimeIndex,
    input_len: int,
    pred_len: int,
    first_target_start: pd.Timestamp,
    last_target_end: pd.Timestamp,
    stride: int,
) -> List[int]:
    stride = max(int(stride), 1)
    valid: List[int] = []
    max_i = len(times) - input_len - pred_len
    for i in range(max_i + 1):
        first_target = times[i + input_len]
        last_target = first_target + pd.Timedelta(days=pred_len - 1)
        if first_target >= first_target_start and last_target <= last_target_end:
            valid.append(i)
    return valid[::stride]


def cell_area_grid_km2(lat: Optional[np.ndarray], lon: Optional[np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
    height, width = shape
    if lat is None or lon is None or lat.size < 2 or lon.size < 2:
        return np.ones(shape, dtype=np.float64)
    dlat = float(np.nanmedian(np.abs(np.diff(lat))))
    dlon = float(np.nanmedian(np.abs(np.diff(lon))))
    dlat_rad = math.radians(dlat)
    dlon_rad = math.radians(dlon)
    lat_rad = np.radians(lat)
    lat_south = lat_rad - 0.5 * dlat_rad
    lat_north = lat_rad + 0.5 * dlat_rad
    row_area = (EARTH_RADIUS_KM**2) * dlon_rad * np.abs(np.sin(lat_north) - np.sin(lat_south))
    if row_area.size != height:
        return np.ones(shape, dtype=np.float64)
    return np.repeat(row_area[:, None], width, axis=1)


def grid_spacing_km(lat: Optional[np.ndarray], lon: Optional[np.ndarray], shape: Tuple[int, int]) -> Tuple[float, np.ndarray]:
    height, _ = shape
    if lat is None or lon is None or lat.size < 2 or lon.size < 2:
        return 1.0, np.ones(height, dtype=np.float64)
    dlat = float(np.nanmedian(np.abs(np.diff(lat))))
    dlon = float(np.nanmedian(np.abs(np.diff(lon))))
    dy = EARTH_RADIUS_KM * math.radians(dlat)
    dx = EARTH_RADIUS_KM * math.radians(dlon) * np.cos(np.radians(lat))
    if dx.size != height:
        dx = np.ones(height, dtype=np.float64)
    return float(dy), dx.astype(np.float64)


def sst_grad_mag_per_km(sst: np.ndarray, dy_km: float, dx_by_row_km: np.ndarray) -> np.ndarray:
    arr = np.asarray(sst, dtype=np.float64)
    dx = np.zeros_like(arr, dtype=np.float64)
    dy = np.zeros_like(arr, dtype=np.float64)
    dx[:, 1:-1] = (arr[:, 2:] - arr[:, :-2]) * 0.5
    dx[:, 0] = arr[:, 1] - arr[:, 0]
    dx[:, -1] = arr[:, -1] - arr[:, -2]
    dy[1:-1, :] = (arr[2:, :] - arr[:-2, :]) * 0.5
    dy[0, :] = arr[1, :] - arr[0, :]
    dy[-1, :] = arr[-1, :] - arr[-2, :]
    dx_scale = np.maximum(dx_by_row_km[:, None], 1e-6)
    dy_scale = max(float(dy_km), 1e-6)
    return np.sqrt(np.square(dx / dx_scale) + np.square(dy / dy_scale))


def coast_distance_km(ocean_mask: Optional[np.ndarray], dy_km: float, dx_by_row_km: np.ndarray) -> Optional[np.ndarray]:
    if ocean_mask is None or ndi is None:
        return None
    mask = np.asarray(ocean_mask, dtype=bool)
    if mask.size == 0 or mask.all():
        return None
    mean_dx = float(np.nanmean(dx_by_row_km)) if np.isfinite(dx_by_row_km).any() else 1.0
    # Distance from every ocean pixel to the nearest land/masked pixel.
    return ndi.distance_transform_edt(mask, sampling=(float(dy_km), mean_dx)).astype(np.float32)


def init_stat() -> Dict[str, float]:
    return {
        "valid_cells": 0.0,
        "strong_cells": 0.0,
        "strong_area_km2": 0.0,
        "front_overlap_cells": 0.0,
        "near_coast_cells": 0.0,
        "tendency_abs_sum": 0.0,
        "sample_count": 0.0,
    }


def update_stat(
    stat: Dict[str, float],
    valid: np.ndarray,
    strong: np.ndarray,
    tendency: np.ndarray,
    area_grid: np.ndarray,
    high_front: Optional[np.ndarray],
    near_coast: Optional[np.ndarray],
) -> None:
    valid_count = float(valid.sum())
    strong_count = float(strong.sum())
    stat["valid_cells"] += valid_count
    stat["strong_cells"] += strong_count
    stat["sample_count"] += 1.0
    if strong_count <= 0:
        return
    stat["strong_area_km2"] += float(area_grid[strong].sum())
    stat["tendency_abs_sum"] += float(np.abs(tendency[strong]).sum())
    if high_front is not None:
        stat["front_overlap_cells"] += float((strong & high_front).sum())
    if near_coast is not None:
        stat["near_coast_cells"] += float((strong & near_coast).sum())


def finalize_stat_row(keys: Dict[str, Any], stat: Dict[str, float]) -> Dict[str, Any]:
    strong_cells = float(stat["strong_cells"])
    valid_cells = float(stat["valid_cells"])
    row = dict(keys)
    row.update(
        {
            "sample_count": int(stat["sample_count"]),
            "valid_cells": valid_cells,
            "strong_cells": strong_cells,
            "strong_fraction": strong_cells / valid_cells if valid_cells > 0 else float("nan"),
            "strong_area_km2": float(stat["strong_area_km2"]),
            "mean_abs_tendency_C": stat["tendency_abs_sum"] / strong_cells if strong_cells > 0 else float("nan"),
            "front_overlap_fraction": stat["front_overlap_cells"] / strong_cells if strong_cells > 0 else float("nan"),
            "near_coast_fraction": stat["near_coast_cells"] / strong_cells if strong_cells > 0 else float("nan"),
        }
    )
    return row


def safe_fraction(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(num, np.nan, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def save_map(
    path: Path,
    data: np.ndarray,
    lat: Optional[np.ndarray],
    lon: Optional[np.ndarray],
    title: str,
    cmap: str = "magma",
    vmin: Optional[float] = 0.0,
    vmax: Optional[float] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    masked = np.ma.masked_invalid(data)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    extent = None
    if lat is not None and lon is not None:
        extent = [float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))]
    im = ax.imshow(masked, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_month_curve(path: Path, rows: List[Dict[str, Any]], event_type: str) -> None:
    event_rows = [row for row in rows if row["event_type"] == event_type and row["lead_day"] == "all"]
    if not event_rows:
        return
    event_rows = sorted(event_rows, key=lambda item: int(item["month"]))
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    ax.plot(
        [int(row["month"]) for row in event_rows],
        [float(row["strong_fraction"]) for row in event_rows],
        marker="o",
        linewidth=1.8,
    )
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Month")
    ax.set_ylabel("Strong tendency fraction")
    ax.set_title(f"Monthly Frequency: {event_type}")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_lat_lon_bins(
    lat: Optional[np.ndarray],
    lon: Optional[np.ndarray],
    lat_bin_size: float,
    lon_bin_size: float,
    shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    height, width = shape
    if lat is None:
        lat = np.arange(height, dtype=np.float64)
    if lon is None:
        lon = np.arange(width, dtype=np.float64)
    lat_edges = np.arange(math.floor(float(np.nanmin(lat)) / lat_bin_size) * lat_bin_size, float(np.nanmax(lat)) + lat_bin_size, lat_bin_size)
    lon_edges = np.arange(math.floor(float(np.nanmin(lon)) / lon_bin_size) * lon_bin_size, float(np.nanmax(lon)) + lon_bin_size, lon_bin_size)
    if lat_edges.size < 2:
        lat_edges = np.asarray([float(np.nanmin(lat)), float(np.nanmax(lat)) + 1.0])
    if lon_edges.size < 2:
        lon_edges = np.asarray([float(np.nanmin(lon)), float(np.nanmax(lon)) + 1.0])
    return lat_edges, lon_edges


def hotspot_bins(
    strong_map: np.ndarray,
    valid_map: np.ndarray,
    area_grid: np.ndarray,
    lat: Optional[np.ndarray],
    lon: Optional[np.ndarray],
    lat_edges: np.ndarray,
    lon_edges: np.ndarray,
    event_type: str,
    lead_day: str,
    top_k: int,
) -> List[Dict[str, Any]]:
    height, width = strong_map.shape
    if lat is None:
        lat = np.arange(height, dtype=np.float64)
    if lon is None:
        lon = np.arange(width, dtype=np.float64)
    rows: List[Dict[str, Any]] = []
    for i in range(len(lat_edges) - 1):
        lat_mask = (lat >= lat_edges[i]) & (lat < lat_edges[i + 1])
        if i == len(lat_edges) - 2:
            lat_mask = (lat >= lat_edges[i]) & (lat <= lat_edges[i + 1])
        if not lat_mask.any():
            continue
        for j in range(len(lon_edges) - 1):
            lon_mask = (lon >= lon_edges[j]) & (lon < lon_edges[j + 1])
            if j == len(lon_edges) - 2:
                lon_mask = (lon >= lon_edges[j]) & (lon <= lon_edges[j + 1])
            if not lon_mask.any():
                continue
            region = lat_mask[:, None] & lon_mask[None, :]
            valid_cells = float(valid_map[region].sum())
            strong_cells = float(strong_map[region].sum())
            if valid_cells <= 0 or strong_cells <= 0:
                continue
            rows.append(
                {
                    "event_type": event_type,
                    "lead_day": lead_day,
                    "lat_min": float(lat_edges[i]),
                    "lat_max": float(lat_edges[i + 1]),
                    "lon_min": float(lon_edges[j]),
                    "lon_max": float(lon_edges[j + 1]),
                    "valid_cells": valid_cells,
                    "strong_cells": strong_cells,
                    "strong_fraction": strong_cells / valid_cells,
                    "strong_area_km2": float((strong_map * area_grid)[region].sum()),
                }
            )
    rows.sort(key=lambda item: (item["strong_fraction"], item["strong_area_km2"]), reverse=True)
    for rank, row in enumerate(rows[:top_k], start=1):
        row["rank"] = rank
    return rows[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--sst-path", default=None)
    parser.add_argument("--var", default=None)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--leads", type=int, nargs="*", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--front-percentile", type=float, default=90.0)
    parser.add_argument("--near-coast-km", type=float, default=100.0)
    parser.add_argument("--lat-bin-size", type=float, default=5.0)
    parser.add_argument("--lon-bin-size", type=float, default=5.0)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-preload", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    sst_path = args.sst_path or data_cfg["sst_path"]
    output_dir = ensure_dir(
        args.output or str(Path("outputs") / "strong_tendency_patterns" / f"{Path(args.config).stem}_{args.split}")
    )

    ds = xr.open_dataset(sst_path)
    try:
        sst_var = _first_existing_var(ds, [args.var or data_cfg.get("variables", {}).get("sst", "sst"), "sst", "ssta"])
        time_name = _time_coord(ds)
        lat_name, lon_name, lat, lon = normalized_coords(ds)
        da = normalize_dataarray(ds[sst_var], ds, time_name, lat_name, lon_name)
        times = pd.DatetimeIndex(pd.to_datetime(ds[time_name].values).normalize())
        input_len = int(data_cfg["input_len"])
        pred_len = int(data_cfg["pred_len"])
        leads = args.leads if args.leads else list(range(1, pred_len + 1))
        leads = sorted({int(lead) for lead in leads if 1 <= int(lead) <= pred_len})
        if not leads:
            raise ValueError(f"No valid leads selected. pred_len={pred_len}, requested={args.leads}.")

        first_target_start = pd.Timestamp(args.start or data_cfg[f"{args.split}_start"])
        last_target_end = pd.Timestamp(args.end or data_cfg[f"{args.split}_end"])
        split_stride = int(args.stride if args.stride is not None else data_cfg.get(f"{args.split}_stride", data_cfg.get("window_stride", 1)))
        sample_indices = build_sample_indices(times, input_len, pred_len, first_target_start, last_target_end, split_stride)
        if args.max_samples is not None and args.max_samples > 0:
            sample_indices = sample_indices[: int(args.max_samples)]
        if not sample_indices:
            raise ValueError("No samples found for the requested split/date range.")

        mask = None
        if data_cfg.get("ocean_mask_path"):
            mask = _load_static_mask(data_cfg["ocean_mask_path"], data_cfg.get("ocean_mask_var", "ocean_mask")) > 0

        first_needed = min(idx + input_len - 1 for idx in sample_indices)
        last_needed = max(idx + input_len + max(leads) - 1 for idx in sample_indices)
        if args.no_preload:
            sst_window = None
            offset = 0
        else:
            sst_window = da.isel({time_name: slice(first_needed, last_needed + 1)}).values.astype(np.float32)
            offset = first_needed

        def read_sst(time_index: int) -> np.ndarray:
            if sst_window is not None:
                return sst_window[time_index - offset]
            return da.isel({time_name: int(time_index)}).values.astype(np.float32)

        sample0 = read_sst(first_needed)
        height, width = sample0.shape
        if mask is not None and mask.shape != (height, width):
            raise ValueError(f"Ocean mask shape {mask.shape} does not match SST shape {(height, width)}.")
        area_grid = cell_area_grid_km2(lat, lon, (height, width))
        dy_km, dx_by_row_km = grid_spacing_km(lat, lon, (height, width))
        coast_km = coast_distance_km(mask, dy_km, dx_by_row_km)
        near_coast = None if coast_km is None else coast_km <= float(args.near_coast_km)
        if mask is not None and near_coast is not None:
            near_coast = near_coast & mask

        valid_maps = np.zeros((len(leads), height, width), dtype=np.float64)
        strong_maps = {event_type: np.zeros((len(leads), height, width), dtype=np.float64) for event_type in EVENT_TYPES}
        front_maps = {event_type: np.zeros((len(leads), height, width), dtype=np.float64) for event_type in EVENT_TYPES}
        coast_maps = {event_type: np.zeros((len(leads), height, width), dtype=np.float64) for event_type in EVENT_TYPES}

        lead_stats: Dict[Tuple[str, int], Dict[str, float]] = defaultdict(init_stat)
        month_stats: Dict[Tuple[str, str, int], Dict[str, float]] = defaultdict(init_stat)
        season_stats: Dict[Tuple[str, str, str], Dict[str, float]] = defaultdict(init_stat)

        for base_index in tqdm(sample_indices, desc="diagnose strong tendency patterns"):
            last_index = base_index + input_len - 1
            last_sst = read_sst(last_index)
            valid_last = np.isfinite(last_sst)
            if mask is not None:
                valid_last = valid_last & mask
            grad = sst_grad_mag_per_km(last_sst, dy_km, dx_by_row_km)
            grad_valid_values = grad[valid_last & np.isfinite(grad)]
            high_front = None
            if grad_valid_values.size:
                front_threshold = float(np.nanpercentile(grad_valid_values, float(args.front_percentile)))
                high_front = np.isfinite(grad) & (grad >= front_threshold)
                if mask is not None:
                    high_front = high_front & mask

            for lead_pos, lead_day in enumerate(leads):
                target_index = base_index + input_len + lead_day - 1
                target_sst = read_sst(target_index)
                valid = valid_last & np.isfinite(target_sst)
                if not valid.any():
                    continue
                target_date = times[target_index]
                month = int(target_date.month)
                season = SEASON_BY_MONTH[month]
                tendency = target_sst - last_sst
                event_masks = {
                    "strong_abs": valid & (np.abs(tendency) >= float(args.threshold)),
                    "strong_warming": valid & (tendency >= float(args.threshold)),
                    "strong_cooling": valid & (tendency <= -float(args.threshold)),
                }
                valid_maps[lead_pos] += valid.astype(np.float64)
                for event_type, strong in event_masks.items():
                    strong_f = strong.astype(np.float64)
                    strong_maps[event_type][lead_pos] += strong_f
                    if high_front is not None:
                        front_maps[event_type][lead_pos] += (strong & high_front).astype(np.float64)
                    if near_coast is not None:
                        coast_maps[event_type][lead_pos] += (strong & near_coast).astype(np.float64)
                    update_stat(
                        lead_stats[(event_type, lead_day)],
                        valid,
                        strong,
                        tendency,
                        area_grid,
                        high_front,
                        near_coast,
                    )
                    update_stat(
                        lead_stats[(event_type, 0)],
                        valid,
                        strong,
                        tendency,
                        area_grid,
                        high_front,
                        near_coast,
                    )
                    update_stat(
                        month_stats[(event_type, "all", month)],
                        valid,
                        strong,
                        tendency,
                        area_grid,
                        high_front,
                        near_coast,
                    )
                    update_stat(
                        month_stats[(event_type, str(lead_day), month)],
                        valid,
                        strong,
                        tendency,
                        area_grid,
                        high_front,
                        near_coast,
                    )
                    update_stat(
                        season_stats[(event_type, "all", season)],
                        valid,
                        strong,
                        tendency,
                        area_grid,
                        high_front,
                        near_coast,
                    )
                    update_stat(
                        season_stats[(event_type, str(lead_day), season)],
                        valid,
                        strong,
                        tendency,
                        area_grid,
                        high_front,
                        near_coast,
                    )

        lead_rows = [
            finalize_stat_row(
                {"event_type": event_type, "lead_day": "all" if lead_day == 0 else int(lead_day)},
                stat,
            )
            for (event_type, lead_day), stat in sorted(lead_stats.items(), key=lambda item: (item[0][0], item[0][1]))
        ]
        month_rows = [
            finalize_stat_row({"event_type": event_type, "lead_day": lead_day, "month": int(month)}, stat)
            for (event_type, lead_day, month), stat in sorted(month_stats.items(), key=lambda item: (item[0][0], item[0][1], item[0][2]))
        ]
        season_rows = [
            finalize_stat_row({"event_type": event_type, "lead_day": lead_day, "season": season}, stat)
            for (event_type, lead_day, season), stat in sorted(season_stats.items(), key=lambda item: (item[0][0], item[0][1], item[0][2]))
        ]

        lat_edges, lon_edges = make_lat_lon_bins(lat, lon, float(args.lat_bin_size), float(args.lon_bin_size), (height, width))
        hotspot_rows: List[Dict[str, Any]] = []
        for event_type in EVENT_TYPES:
            all_strong = strong_maps[event_type].sum(axis=0)
            all_valid = valid_maps.sum(axis=0)
            hotspot_rows.extend(
                hotspot_bins(
                    all_strong,
                    all_valid,
                    area_grid,
                    lat,
                    lon,
                    lat_edges,
                    lon_edges,
                    event_type,
                    "all",
                    int(args.top_k),
                )
            )
            for lead_pos, lead_day in enumerate(leads):
                hotspot_rows.extend(
                    hotspot_bins(
                        strong_maps[event_type][lead_pos],
                        valid_maps[lead_pos],
                        area_grid,
                        lat,
                        lon,
                        lat_edges,
                        lon_edges,
                        event_type,
                        str(lead_day),
                        int(args.top_k),
                    )
                )

        write_csv(output_dir / "lead_summary.csv", lead_rows)
        write_csv(output_dir / "monthly_summary.csv", month_rows)
        write_csv(output_dir / "seasonal_summary.csv", season_rows)
        write_csv(output_dir / "hotspot_bins.csv", hotspot_rows)

        maps_dir = output_dir / "maps"
        for event_type in EVENT_TYPES:
            all_valid = valid_maps.sum(axis=0)
            all_strong = strong_maps[event_type].sum(axis=0)
            freq = safe_fraction(all_strong, all_valid)
            save_map(maps_dir / f"{event_type}_frequency_all.png", freq, lat, lon, f"{event_type} frequency, all leads")
            front_freq = safe_fraction(front_maps[event_type].sum(axis=0), all_strong)
            save_map(maps_dir / f"{event_type}_front_overlap_all.png", front_freq, lat, lon, f"{event_type} front-overlap fraction")
            if near_coast is not None:
                coast_freq = safe_fraction(coast_maps[event_type].sum(axis=0), all_strong)
                save_map(maps_dir / f"{event_type}_near_coast_overlap_all.png", coast_freq, lat, lon, f"{event_type} near-coast fraction")
            for lead_pos, lead_day in enumerate(leads):
                freq = safe_fraction(strong_maps[event_type][lead_pos], valid_maps[lead_pos])
                save_map(
                    maps_dir / f"{event_type}_frequency_day{lead_day}.png",
                    freq,
                    lat,
                    lon,
                    f"{event_type} frequency, lead day {lead_day}",
                )
            save_month_curve(output_dir / f"{event_type}_monthly_frequency.png", month_rows, event_type)

        top_months = {}
        top_seasons = {}
        top_hotspots = {}
        for event_type in EVENT_TYPES:
            event_month_rows = [row for row in month_rows if row["event_type"] == event_type and row["lead_day"] == "all"]
            event_month_rows.sort(key=lambda row: row["strong_fraction"], reverse=True)
            top_months[event_type] = event_month_rows[:5]
            event_season_rows = [row for row in season_rows if row["event_type"] == event_type and row["lead_day"] == "all"]
            event_season_rows.sort(key=lambda row: row["strong_fraction"], reverse=True)
            top_seasons[event_type] = event_season_rows[:4]
            event_hotspots = [row for row in hotspot_rows if row["event_type"] == event_type and row["lead_day"] == "all"]
            event_hotspots.sort(key=lambda row: (row["strong_fraction"], row["strong_area_km2"]), reverse=True)
            top_hotspots[event_type] = event_hotspots[:10]

        report = {
            "config": args.config,
            "sst_path": sst_path,
            "sst_var": sst_var,
            "split": args.split,
            "threshold_C": float(args.threshold),
            "front_percentile": float(args.front_percentile),
            "near_coast_km": float(args.near_coast_km),
            "input_len": input_len,
            "pred_len": pred_len,
            "leads": leads,
            "sample_stride": split_stride,
            "sample_count": int(len(sample_indices)),
            "time_range": {
                "first_target_start": str(first_target_start.date()),
                "last_target_end": str(last_target_end.date()),
                "first_sample_last_sst_date": str(times[sample_indices[0] + input_len - 1].date()),
                "last_sample_last_sst_date": str(times[sample_indices[-1] + input_len - 1].date()),
            },
            "grid": {
                "height": int(height),
                "width": int(width),
                "lat_min": None if lat is None else float(np.nanmin(lat)),
                "lat_max": None if lat is None else float(np.nanmax(lat)),
                "lon_min": None if lon is None else float(np.nanmin(lon)),
                "lon_max": None if lon is None else float(np.nanmax(lon)),
                "lat_bin_size": float(args.lat_bin_size),
                "lon_bin_size": float(args.lon_bin_size),
            },
            "top_months": top_months,
            "top_seasons": top_seasons,
            "top_hotspots": top_hotspots,
            "outputs": {
                "lead_summary": str(output_dir / "lead_summary.csv"),
                "monthly_summary": str(output_dir / "monthly_summary.csv"),
                "seasonal_summary": str(output_dir / "seasonal_summary.csv"),
                "hotspot_bins": str(output_dir / "hotspot_bins.csv"),
                "maps_dir": str(maps_dir),
            },
        }
        with open(output_dir / "strong_tendency_patterns.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=json_default)

        print("\n========== STRONG TENDENCY PATTERN SUMMARY ==========")
        print(f"split: {args.split}")
        print(f"samples: {len(sample_indices)}, leads={leads}, threshold={float(args.threshold):.3f} C")
        for event_type in EVENT_TYPES:
            event_all = next((row for row in lead_rows if row["event_type"] == event_type and row["lead_day"] == "all"), None)
            if event_all is None:
                continue
            months = ", ".join(str(row["month"]) for row in top_months[event_type][:3])
            hotspots = top_hotspots[event_type][:3]
            hotspot_text = "; ".join(
                f"{row['lat_min']:.1f}-{row['lat_max']:.1f}N,{row['lon_min']:.1f}-{row['lon_max']:.1f}E"
                for row in hotspots
            )
            print(
                f"{event_type}: fraction={event_all['strong_fraction']:.5f}, "
                f"front_overlap={event_all['front_overlap_fraction']:.3f}, "
                f"near_coast={event_all['near_coast_fraction']:.3f}, top_months={months}"
            )
            if hotspot_text:
                print(f"  top_hotspots: {hotspot_text}")
        print(f"output: {output_dir}")
        print("=====================================================\n")
    finally:
        ds.close()


if __name__ == "__main__":
    main()

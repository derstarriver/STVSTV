from __future__ import annotations

import argparse
import csv
import json
import math
import sys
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
except Exception:  # pragma: no cover - fallback is for minimal environments.
    ndi = None


EARTH_RADIUS_KM = 6371.0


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


def parse_latent_shape(text: str) -> Tuple[int, int]:
    normalized = text.lower().replace(",", "x").replace("*", "x")
    parts = [p.strip() for p in normalized.split("x") if p.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected latent shape like 21x31, got {text!r}.")
    h, w = int(parts[0]), int(parts[1])
    if h <= 0 or w <= 0:
        raise argparse.ArgumentTypeError(f"Latent shape values must be positive, got {text!r}.")
    return h, w


def normalized_coords(ds: xr.Dataset) -> Tuple[Optional[str], Optional[str], Optional[np.ndarray], Optional[np.ndarray]]:
    lat_name = _lat_coord(ds)
    lon_name = _lon_coord(ds)
    lat = None if lat_name is None else np.asarray(ds[lat_name].values, dtype=np.float64)
    lon = None if lon_name is None else np.asarray(ds[lon_name].values, dtype=np.float64)
    if lat is not None and lat.size > 1 and lat[0] > lat[-1]:
        lat = lat[::-1]
    return lat_name, lon_name, lat, lon


def normalize_dataarray(da: xr.DataArray, ds: xr.Dataset, time_name: str, lat_name: Optional[str], lon_name: Optional[str]) -> xr.DataArray:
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
    height, width = shape
    if lat is None or lon is None or lat.size < 2 or lon.size < 2:
        return 1.0, np.ones(height, dtype=np.float64)
    dlat = float(np.nanmedian(np.abs(np.diff(lat))))
    dlon = float(np.nanmedian(np.abs(np.diff(lon))))
    dy = EARTH_RADIUS_KM * math.radians(dlat)
    dx = EARTH_RADIUS_KM * math.radians(dlon) * np.cos(np.radians(lat))
    if dx.size != height:
        dx = np.ones(height, dtype=np.float64)
    return float(dy), dx.astype(np.float64)


def label_components(mask: np.ndarray, connectivity: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    if ndi is not None:
        if connectivity == 4:
            structure = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
        else:
            structure = np.ones((3, 3), dtype=np.int8)
        labels, count = ndi.label(mask, structure=structure)
        objects = ndi.find_objects(labels)
        components: List[Tuple[np.ndarray, np.ndarray]] = []
        for label_id in range(1, count + 1):
            slc = objects[label_id - 1]
            if slc is None:
                continue
            sub = labels[slc] == label_id
            ys, xs = np.nonzero(sub)
            components.append((ys + slc[0].start, xs + slc[1].start))
        return components
    return label_components_fallback(mask, connectivity)


def label_components_fallback(mask: np.ndarray, connectivity: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    if connectivity == 4:
        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    else:
        neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    components: List[Tuple[np.ndarray, np.ndarray]] = []
    for y0 in range(height):
        for x0 in range(width):
            if not mask[y0, x0] or visited[y0, x0]:
                continue
            stack = [(y0, x0)]
            visited[y0, x0] = True
            ys: List[int] = []
            xs: List[int] = []
            while stack:
                y, x = stack.pop()
                ys.append(y)
                xs.append(x)
                for dy, dx in neighbors:
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < height and 0 <= xx < width and mask[yy, xx] and not visited[yy, xx]:
                        visited[yy, xx] = True
                        stack.append((yy, xx))
            components.append((np.asarray(ys, dtype=np.int64), np.asarray(xs, dtype=np.int64)))
    return components


def component_row(
    *,
    sample_id: int,
    base_index: int,
    last_date: pd.Timestamp,
    target_date: pd.Timestamp,
    lead_day: int,
    event_type: str,
    ys: np.ndarray,
    xs: np.ndarray,
    tendency: np.ndarray,
    area_grid: np.ndarray,
    lat: Optional[np.ndarray],
    dy_km: float,
    dx_by_row_km: np.ndarray,
) -> Dict[str, Any]:
    cell_count = int(ys.size)
    area_km2 = float(area_grid[ys, xs].sum())
    equivalent_diameter_km = float(2.0 * math.sqrt(max(area_km2, 0.0) / math.pi))
    min_y, max_y = int(ys.min()), int(ys.max())
    min_x, max_x = int(xs.min()), int(xs.max())
    bbox_height_km = float((max_y - min_y + 1) * dy_km)
    mean_dx = float(np.nanmean(dx_by_row_km[ys])) if ys.size else float("nan")
    bbox_width_km = float((max_x - min_x + 1) * mean_dx)
    values = tendency[ys, xs].astype(np.float64)
    mean_lat = float(np.nanmean(lat[ys])) if lat is not None and ys.size else float("nan")
    return {
        "sample_id": int(sample_id),
        "base_index": int(base_index),
        "last_date": str(last_date.date()),
        "target_date": str(target_date.date()),
        "lead_day": int(lead_day),
        "event_type": event_type,
        "cell_count": cell_count,
        "area_km2": area_km2,
        "equivalent_diameter_km": equivalent_diameter_km,
        "bbox_height_km": bbox_height_km,
        "bbox_width_km": bbox_width_km,
        "bbox_long_axis_km": float(max(bbox_height_km, bbox_width_km)),
        "bbox_short_axis_km": float(min(bbox_height_km, bbox_width_km)),
        "mean_lat": mean_lat,
        "mean_tendency_C": float(np.nanmean(values)),
        "mean_abs_tendency_C": float(np.nanmean(np.abs(values))),
        "max_abs_tendency_C": float(np.nanmax(np.abs(values))),
    }


def percentile_dict(values: np.ndarray, prefix: str) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_p25": float("nan"),
            f"{prefix}_p50": float("nan"),
            f"{prefix}_p75": float("nan"),
            f"{prefix}_p90": float("nan"),
            f"{prefix}_p95": float("nan"),
        }
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_p25": float(np.percentile(values, 25)),
        f"{prefix}_p50": float(np.percentile(values, 50)),
        f"{prefix}_p75": float(np.percentile(values, 75)),
        f"{prefix}_p90": float(np.percentile(values, 90)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
    }


def summarize_events(
    events: List[Dict[str, Any]],
    lead_stats: Dict[Tuple[str, int], Dict[str, float]],
    latent_shapes: Sequence[Tuple[int, int]],
    domain_shape: Tuple[int, int],
    domain_area_km2: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    summary_rows: List[Dict[str, Any]] = []
    payload: Dict[str, Any] = {"by_event_type": {}, "latent_constraints": {}}
    event_types = ["strong_abs", "strong_warming", "strong_cooling"]
    leads = sorted({lead for _, lead in lead_stats})
    for event_type in event_types:
        type_events = [row for row in events if row["event_type"] == event_type]
        payload["by_event_type"][event_type] = {
            "event_count": int(len(type_events)),
            **percentile_dict(np.asarray([row["equivalent_diameter_km"] for row in type_events]), "diameter_km"),
            **percentile_dict(np.asarray([row["area_km2"] for row in type_events]), "area_km2"),
            **percentile_dict(np.asarray([row["bbox_long_axis_km"] for row in type_events]), "bbox_long_axis_km"),
            **percentile_dict(np.asarray([row["cell_count"] for row in type_events]), "cell_count"),
        }
        for lead_day in leads:
            key = (event_type, lead_day)
            stat = lead_stats.get(key, {"valid_cells": 0.0, "strong_cells": 0.0, "event_count": 0.0})
            lead_events = [row for row in type_events if int(row["lead_day"]) == int(lead_day)]
            valid_cells = float(stat.get("valid_cells", 0.0))
            strong_cells = float(stat.get("strong_cells", 0.0))
            row = {
                "event_type": event_type,
                "lead_day": int(lead_day),
                "valid_cells": valid_cells,
                "strong_cells": strong_cells,
                "strong_cell_fraction": strong_cells / valid_cells if valid_cells > 0 else float("nan"),
                "event_count": int(len(lead_events)),
                **percentile_dict(np.asarray([item["equivalent_diameter_km"] for item in lead_events]), "diameter_km"),
                **percentile_dict(np.asarray([item["area_km2"] for item in lead_events]), "area_km2"),
                **percentile_dict(np.asarray([item["bbox_long_axis_km"] for item in lead_events]), "bbox_long_axis_km"),
                **percentile_dict(np.asarray([item["cell_count"] for item in lead_events]), "cell_count"),
            }
            summary_rows.append(row)

    event_area = np.asarray([row["area_km2"] for row in events if row["event_type"] == "strong_abs"], dtype=np.float64)
    event_diameter = np.asarray(
        [row["equivalent_diameter_km"] for row in events if row["event_type"] == "strong_abs"], dtype=np.float64
    )
    grid_h, grid_w = domain_shape
    for latent_h, latent_w in latent_shapes:
        latent_cell_area = domain_area_km2 / float(latent_h * latent_w)
        latent_cell_diameter = 2.0 * math.sqrt(latent_cell_area / math.pi)
        shape_key = f"{latent_h}x{latent_w}"
        payload["latent_constraints"][shape_key] = {
            "latent_h": int(latent_h),
            "latent_w": int(latent_w),
            "raw_cells_per_latent_h": float(grid_h / latent_h),
            "raw_cells_per_latent_w": float(grid_w / latent_w),
            "estimated_latent_cell_area_km2": float(latent_cell_area),
            "estimated_latent_cell_equivalent_diameter_km": float(latent_cell_diameter),
            "strong_abs_events_area_lt_1_cell_fraction": float(np.mean(event_area < latent_cell_area))
            if event_area.size
            else float("nan"),
            "strong_abs_events_area_lt_4_cells_fraction": float(np.mean(event_area < 4.0 * latent_cell_area))
            if event_area.size
            else float("nan"),
            "strong_abs_events_diameter_lt_1_cell_fraction": float(np.mean(event_diameter < latent_cell_diameter))
            if event_diameter.size
            else float("nan"),
            "strong_abs_events_diameter_lt_2_cells_fraction": float(np.mean(event_diameter < 2.0 * latent_cell_diameter))
            if event_diameter.size
            else float("nan"),
        }
    return summary_rows, payload


def save_histogram(path: Path, events: List[Dict[str, Any]], field: str, title: str, xlabel: str) -> None:
    series = []
    labels = []
    for event_type in ["strong_abs", "strong_warming", "strong_cooling"]:
        values = np.asarray([row[field] for row in events if row["event_type"] == event_type], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size:
            series.append(values)
            labels.append(event_type)
    if not series:
        return
    all_values = np.concatenate(series)
    upper = float(np.percentile(all_values, 99))
    upper = max(upper, 1.0)
    bins = np.linspace(0.0, upper, 60)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for values, label in zip(series, labels):
        ax.hist(np.clip(values, 0.0, upper), bins=bins, histtype="step", linewidth=1.8, density=True, label=label)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_lead_curve(path: Path, summary_rows: List[Dict[str, Any]], field: str, title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for event_type in ["strong_abs", "strong_warming", "strong_cooling"]:
        rows = [row for row in summary_rows if row["event_type"] == event_type]
        if not rows:
            continue
        rows = sorted(rows, key=lambda item: item["lead_day"])
        ax.plot(
            [row["lead_day"] for row in rows],
            [row[field] for row in rows],
            marker="o",
            linewidth=1.8,
            label=event_type,
        )
    ax.set_title(title)
    ax.set_xlabel("Lead day")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Config used to define SST path, split dates, input_len, pred_len, and mask.")
    parser.add_argument("--output", default=None)
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--sst-path", default=None)
    parser.add_argument("--var", default=None)
    parser.add_argument("--start", default=None, help="Override first target date for analysis.")
    parser.add_argument("--end", default=None, help="Override last target date for analysis.")
    parser.add_argument("--stride", type=int, default=None, help="Override split sample stride.")
    parser.add_argument("--leads", type=int, nargs="*", default=None, help="Lead days to analyze. Default: all leads.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Strong tendency threshold in degC.")
    parser.add_argument("--min-cells", type=int, default=1, help="Ignore connected components smaller than this many raw grid cells.")
    parser.add_argument("--connectivity", type=int, choices=[4, 8], default=8)
    parser.add_argument("--latent-shapes", type=parse_latent_shape, nargs="*", default=[(21, 31), (41, 61)])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-events-csv", type=int, default=300000)
    parser.add_argument("--no-preload", action="store_true", help="Read SST slices lazily instead of loading the analyzed time span.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    sst_path = args.sst_path or data_cfg["sst_path"]
    output_dir = ensure_dir(args.output or str(Path("outputs") / "tendency_event_scale" / f"{Path(args.config).stem}_{args.split}"))
    pred_len = int(data_cfg["pred_len"])
    input_len = int(data_cfg["input_len"])
    leads = args.leads if args.leads else list(range(1, pred_len + 1))
    leads = sorted({int(lead) for lead in leads if 1 <= int(lead) <= pred_len})
    if not leads:
        raise ValueError(f"No valid leads selected. pred_len={pred_len}, requested={args.leads}.")

    ds = xr.open_dataset(sst_path)
    try:
        sst_var = _first_existing_var(ds, [args.var or data_cfg.get("variables", {}).get("sst", "sst"), "sst", "ssta"])
        time_name = _time_coord(ds)
        lat_name, lon_name, lat, lon = normalized_coords(ds)
        da = normalize_dataarray(ds[sst_var], ds, time_name, lat_name, lon_name)
        times = pd.DatetimeIndex(pd.to_datetime(ds[time_name].values).normalize())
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
        domain_area_km2 = float(area_grid[mask].sum()) if mask is not None else float(area_grid.sum())

        event_rows: List[Dict[str, Any]] = []
        lead_stats: Dict[Tuple[str, int], Dict[str, float]] = {}
        event_types = ["strong_abs", "strong_warming", "strong_cooling"]
        for event_type in event_types:
            for lead in leads:
                lead_stats[(event_type, lead)] = {"valid_cells": 0.0, "strong_cells": 0.0, "event_count": 0.0}

        for sample_id, base_index in enumerate(tqdm(sample_indices, desc="diagnose tendency event scale")):
            last_index = base_index + input_len - 1
            last_sst = read_sst(last_index)
            last_valid = np.isfinite(last_sst)
            if mask is not None:
                last_valid = last_valid & mask
            for lead_day in leads:
                target_index = base_index + input_len + lead_day - 1
                target_sst = read_sst(target_index)
                valid = last_valid & np.isfinite(target_sst)
                valid_cells = float(valid.sum())
                if valid_cells <= 0:
                    continue
                tendency = target_sst - last_sst
                masks = {
                    "strong_abs": valid & (np.abs(tendency) >= float(args.threshold)),
                    "strong_warming": valid & (tendency >= float(args.threshold)),
                    "strong_cooling": valid & (tendency <= -float(args.threshold)),
                }
                for event_type, event_mask in masks.items():
                    strong_cells = float(event_mask.sum())
                    stat = lead_stats[(event_type, lead_day)]
                    stat["valid_cells"] += valid_cells
                    stat["strong_cells"] += strong_cells
                    if strong_cells <= 0:
                        continue
                    components = label_components(event_mask, args.connectivity)
                    for ys, xs in components:
                        if ys.size < int(args.min_cells):
                            continue
                        stat["event_count"] += 1.0
                        event_rows.append(
                            component_row(
                                sample_id=sample_id,
                                base_index=base_index,
                                last_date=times[last_index],
                                target_date=times[target_index],
                                lead_day=lead_day,
                                event_type=event_type,
                                ys=ys,
                                xs=xs,
                                tendency=tendency,
                                area_grid=area_grid,
                                lat=lat,
                                dy_km=dy_km,
                                dx_by_row_km=dx_by_row_km,
                            )
                        )

        summary_rows, payload = summarize_events(
            event_rows,
            lead_stats,
            latent_shapes=args.latent_shapes,
            domain_shape=(height, width),
            domain_area_km2=domain_area_km2,
        )
        lead_rows = []
        for (event_type, lead_day), stat in sorted(lead_stats.items()):
            valid_cells = float(stat["valid_cells"])
            strong_cells = float(stat["strong_cells"])
            lead_rows.append(
                {
                    "event_type": event_type,
                    "lead_day": int(lead_day),
                    "valid_cells": valid_cells,
                    "strong_cells": strong_cells,
                    "strong_cell_fraction": strong_cells / valid_cells if valid_cells > 0 else float("nan"),
                    "event_count": int(stat["event_count"]),
                }
            )

        write_csv(output_dir / "event_scale_summary.csv", summary_rows)
        write_csv(output_dir / "lead_strong_fraction.csv", lead_rows)
        write_csv(output_dir / "event_components.csv", event_rows[: int(args.max_events_csv)])

        save_histogram(
            output_dir / "equivalent_diameter_hist.png",
            event_rows,
            "equivalent_diameter_km",
            "Strong Tendency Event Equivalent Diameter",
            "Equivalent diameter (km)",
        )
        save_histogram(
            output_dir / "bbox_long_axis_hist.png",
            event_rows,
            "bbox_long_axis_km",
            "Strong Tendency Event Long-Axis Span",
            "Long-axis span (km)",
        )
        save_lead_curve(
            output_dir / "median_diameter_by_lead.png",
            summary_rows,
            "diameter_km_p50",
            "Median Strong Event Diameter By Lead",
            "Median equivalent diameter (km)",
        )
        save_lead_curve(
            output_dir / "strong_fraction_by_lead.png",
            summary_rows,
            "strong_cell_fraction",
            "Strong-Tendency Pixel Fraction By Lead",
            "Strong pixel fraction",
        )

        report = {
            "config": args.config,
            "sst_path": sst_path,
            "sst_var": sst_var,
            "split": args.split,
            "threshold_C": float(args.threshold),
            "min_cells": int(args.min_cells),
            "connectivity": int(args.connectivity),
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
                "domain_area_km2": domain_area_km2,
                "mean_cell_area_km2": float(domain_area_km2 / max(float((mask.sum() if mask is not None else height * width)), 1.0)),
            },
            **payload,
            "outputs": {
                "event_components_csv": str(output_dir / "event_components.csv"),
                "event_scale_summary_csv": str(output_dir / "event_scale_summary.csv"),
                "lead_strong_fraction_csv": str(output_dir / "lead_strong_fraction.csv"),
                "equivalent_diameter_hist": str(output_dir / "equivalent_diameter_hist.png"),
                "bbox_long_axis_hist": str(output_dir / "bbox_long_axis_hist.png"),
                "median_diameter_by_lead": str(output_dir / "median_diameter_by_lead.png"),
                "strong_fraction_by_lead": str(output_dir / "strong_fraction_by_lead.png"),
            },
        }
        with open(output_dir / "event_scale_summary.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=json_default)

        strong_abs = payload["by_event_type"].get("strong_abs", {})
        latent_note = payload["latent_constraints"]
        print("\n========== TENDENCY EVENT SCALE SUMMARY ==========")
        print(f"split: {args.split}")
        print(f"samples: {len(sample_indices)}, leads={leads}, threshold={float(args.threshold):.3f} C")
        print(f"strong_abs events: {strong_abs.get('event_count', 0)}")
        print(
            "strong_abs diameter p50/p75/p90: "
            f"{strong_abs.get('diameter_km_p50', float('nan')):.1f} / "
            f"{strong_abs.get('diameter_km_p75', float('nan')):.1f} / "
            f"{strong_abs.get('diameter_km_p90', float('nan')):.1f} km"
        )
        for shape_key, info in latent_note.items():
            print(
                f"latent {shape_key}: cell_diameter~{info['estimated_latent_cell_equivalent_diameter_km']:.1f} km, "
                f"events area<1cell={info['strong_abs_events_area_lt_1_cell_fraction']:.3f}, "
                f"diameter<1cell={info['strong_abs_events_diameter_lt_1_cell_fraction']:.3f}"
            )
        print(f"output: {output_dir}")
        print("=================================================\n")
    finally:
        ds.close()


if __name__ == "__main__":
    main()

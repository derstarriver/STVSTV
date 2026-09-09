from __future__ import annotations

import argparse
import csv
import heapq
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
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import ChannelStats, NetCDFSequenceDataset, _lat_coord, _lon_coord, build_channel_names  # noqa: E402
from src.stv.engine import _batch_context  # noqa: E402
from src.stv.model_factory import build_model  # noqa: E402
from src.stv.utils import attach_runtime_channel_stats, default_device, ensure_dir, load_config  # noqa: E402

try:
    from scipy import ndimage as ndi
except Exception:  # pragma: no cover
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


def load_checkpoint(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_edge(value: str) -> float:
    if value.lower() in {"inf", "+inf", "infinity"}:
        return float("inf")
    return float(value)


def bin_edges_from_args(values: Sequence[str]) -> List[float]:
    edges = [parse_edge(v) for v in values]
    if len(edges) < 2:
        raise ValueError("At least two bin edges are required.")
    for left, right in zip(edges[:-1], edges[1:]):
        if not right > left:
            raise ValueError(f"Bin edges must be strictly increasing, got {edges}.")
    return edges


def find_bin(value: float, edges: Sequence[float]) -> int:
    for idx in range(len(edges) - 1):
        if value >= edges[idx] and value < edges[idx + 1]:
            return idx
    return len(edges) - 2


def bin_label(edges: Sequence[float], idx: int, unit: str) -> str:
    left, right = edges[idx], edges[idx + 1]
    if math.isinf(right):
        return f">={left:g}{unit}"
    return f"{left:g}-{right:g}{unit}"


def normalized_coords(ds) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    lat_name = _lat_coord(ds)
    lon_name = _lon_coord(ds)
    lat = None if lat_name is None else np.asarray(ds[lat_name].values, dtype=np.float64)
    lon = None if lon_name is None else np.asarray(ds[lon_name].values, dtype=np.float64)
    if lat is not None and lat.size > 1 and lat[0] > lat[-1]:
        lat = lat[::-1]
    return lat, lon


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


def label_components(mask: np.ndarray, connectivity: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    if ndi is not None:
        structure = np.ones((3, 3), dtype=np.int8)
        if connectivity == 4:
            structure = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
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
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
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


def restore_sst_for_metrics(
    batch: Dict[str, torch.Tensor],
    pred: torch.Tensor,
    target: torch.Tensor,
    last_sst: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if "target_climatology" not in batch:
        return pred, target, last_sst
    target_clim = batch["target_climatology"].to(device, non_blocking=True)
    last_clim = batch["last_sst_climatology"].to(device, non_blocking=True)
    return pred + target_clim, target + target_clim, last_sst + last_clim


def init_accumulator() -> Dict[str, float]:
    return {
        "event_count": 0.0,
        "pixel_count": 0.0,
        "area_km2": 0.0,
        "sse": 0.0,
        "sae": 0.0,
        "bias_sum": 0.0,
        "true_tendency_sum": 0.0,
        "pred_tendency_sum": 0.0,
        "true_abs_tendency_sum": 0.0,
        "pred_abs_tendency_sum": 0.0,
        "same_sign_count": 0.0,
        "direction_wrong_count": 0.0,
        "same_sign_under_amp_count": 0.0,
        "same_sign_over_amp_count": 0.0,
        "true_tendency_sq_sum": 0.0,
        "pred_tendency_sq_sum": 0.0,
        "true_pred_tendency_sum": 0.0,
        "diameter_sum": 0.0,
        "diameter_min": float("inf"),
        "diameter_max": 0.0,
    }


def update_accumulator(
    acc: Dict[str, float],
    *,
    count: int,
    area_km2: float,
    diameter_km: float,
    err_vals: np.ndarray,
    true_vals: np.ndarray,
    pred_vals: np.ndarray,
) -> None:
    true_vals = np.asarray(true_vals, dtype=np.float64)
    pred_vals = np.asarray(pred_vals, dtype=np.float64)
    err_vals = np.asarray(err_vals, dtype=np.float64)
    true_abs = np.abs(true_vals)
    pred_abs = np.abs(pred_vals)
    same_sign = np.sign(true_vals) == np.sign(pred_vals)
    direction_wrong = ~same_sign
    under_amp = same_sign & (pred_abs < true_abs)
    over_amp = same_sign & (pred_abs > true_abs)

    acc["event_count"] += 1.0
    acc["pixel_count"] += float(count)
    acc["area_km2"] += float(area_km2)
    acc["sse"] += float(np.square(err_vals).sum())
    acc["sae"] += float(np.abs(err_vals).sum())
    acc["bias_sum"] += float(err_vals.sum())
    acc["true_tendency_sum"] += float(true_vals.sum())
    acc["pred_tendency_sum"] += float(pred_vals.sum())
    acc["true_abs_tendency_sum"] += float(true_abs.sum())
    acc["pred_abs_tendency_sum"] += float(pred_abs.sum())
    acc["same_sign_count"] += float(same_sign.sum())
    acc["direction_wrong_count"] += float(direction_wrong.sum())
    acc["same_sign_under_amp_count"] += float(under_amp.sum())
    acc["same_sign_over_amp_count"] += float(over_amp.sum())
    acc["true_tendency_sq_sum"] += float(np.square(true_vals).sum())
    acc["pred_tendency_sq_sum"] += float(np.square(pred_vals).sum())
    acc["true_pred_tendency_sum"] += float((true_vals * pred_vals).sum())
    acc["diameter_sum"] += float(diameter_km)
    acc["diameter_min"] = min(float(acc["diameter_min"]), float(diameter_km))
    acc["diameter_max"] = max(float(acc["diameter_max"]), float(diameter_km))


def finalize_row(keys: Dict[str, Any], acc: Dict[str, float], overall_sse: float, event_type_sse: float) -> Dict[str, Any]:
    pixel_count = float(acc["pixel_count"])
    event_count = float(acc["event_count"])
    sse = float(acc["sse"])
    sae = float(acc["sae"])
    true_abs = float(acc["true_abs_tendency_sum"])
    pred_abs = float(acc["pred_abs_tendency_sum"])
    same_sign = float(acc["same_sign_count"])
    true_sum = float(acc["true_tendency_sum"])
    pred_sum = float(acc["pred_tendency_sum"])
    true_sq = float(acc["true_tendency_sq_sum"])
    pred_sq = float(acc["pred_tendency_sq_sum"])
    true_pred = float(acc["true_pred_tendency_sum"])
    corr_num = true_pred - true_sum * pred_sum / pixel_count if pixel_count > 0 else float("nan")
    corr_den_true = true_sq - true_sum * true_sum / pixel_count if pixel_count > 0 else float("nan")
    corr_den_pred = pred_sq - pred_sum * pred_sum / pixel_count if pixel_count > 0 else float("nan")
    corr_den = math.sqrt(max(corr_den_true, 0.0) * max(corr_den_pred, 0.0)) if pixel_count > 0 else float("nan")
    tendency_corr = corr_num / corr_den if corr_den and corr_den > 0 else float("nan")
    return {
        **keys,
        "event_count": int(event_count),
        "pixel_count": pixel_count,
        "area_km2": float(acc["area_km2"]),
        "sse": sse,
        "overall_sse_fraction": sse / overall_sse if overall_sse > 0 else float("nan"),
        "event_type_sse_fraction": sse / event_type_sse if event_type_sse > 0 else float("nan"),
        "rmse_C": math.sqrt(sse / pixel_count) if pixel_count > 0 else float("nan"),
        "mae_C": sae / pixel_count if pixel_count > 0 else float("nan"),
        "bias_C": float(acc["bias_sum"]) / pixel_count if pixel_count > 0 else float("nan"),
        "mean_true_tendency_C": true_sum / pixel_count if pixel_count > 0 else float("nan"),
        "mean_pred_tendency_C": pred_sum / pixel_count if pixel_count > 0 else float("nan"),
        "mean_true_abs_tendency_C": true_abs / pixel_count if pixel_count > 0 else float("nan"),
        "mean_pred_abs_tendency_C": pred_abs / pixel_count if pixel_count > 0 else float("nan"),
        "pred_true_abs_tendency_ratio": pred_abs / true_abs if true_abs > 0 else float("nan"),
        "same_sign_ratio": same_sign / pixel_count if pixel_count > 0 else float("nan"),
        "direction_wrong_ratio": float(acc["direction_wrong_count"]) / pixel_count if pixel_count > 0 else float("nan"),
        "same_sign_under_amp_ratio": float(acc["same_sign_under_amp_count"]) / same_sign if same_sign > 0 else float("nan"),
        "same_sign_over_amp_ratio": float(acc["same_sign_over_amp_count"]) / same_sign if same_sign > 0 else float("nan"),
        "tendency_corr": tendency_corr,
        "mean_event_diameter_km": float(acc["diameter_sum"]) / event_count if event_count > 0 else float("nan"),
        "min_event_diameter_km": float(acc["diameter_min"]) if math.isfinite(acc["diameter_min"]) else float("nan"),
        "max_event_diameter_km": float(acc["diameter_max"]) if event_count > 0 else float("nan"),
    }


def region_label(lat_value: float, lon_value: float, lat_bin_size: float, lon_bin_size: float) -> str:
    lat_left = math.floor(lat_value / lat_bin_size) * lat_bin_size
    lon_left = math.floor(lon_value / lon_bin_size) * lon_bin_size
    return f"{lat_left:g}-{lat_left + lat_bin_size:g}N,{lon_left:g}-{lon_left + lon_bin_size:g}E"


def save_map(path: Path, data: np.ndarray, title: str, cmap: str = "viridis", center_zero: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    masked = np.ma.masked_invalid(data)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    kwargs = {}
    if center_zero:
        vmax = float(np.nanmax(np.abs(data))) if np.isfinite(data).any() else 1.0
        kwargs = {"vmin": -max(vmax, 1e-6), "vmax": max(vmax, 1e-6)}
    im = ax.imshow(masked, origin="lower", cmap=cmap, **kwargs)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def push_top_event(heap: List[Tuple[float, int, Dict[str, Any]]], row: Dict[str, Any], limit: int) -> int:
    counter = push_top_event.counter
    push_top_event.counter += 1
    item = (float(row["sse"]), counter, row)
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)
    return counter


push_top_event.counter = 0  # type: ignore[attr-defined]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--connectivity", type=int, choices=[4, 8], default=8)
    parser.add_argument("--min-cells", type=int, default=1)
    parser.add_argument("--diameter-bins-km", nargs="*", default=["0", "50", "100", "200", "500", "1000", "inf"])
    parser.add_argument("--large-event-km", type=float, default=1000.0)
    parser.add_argument("--lat-bin-size", type=float, default=5.0)
    parser.add_argument("--lon-bin-size", type=float, default=5.0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--top-events", type=int, default=50000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt = load_checkpoint(args.checkpoint)
    channel_names = ckpt.get("channel_names", build_channel_names(cfg))
    stats = ChannelStats(
        mean=np.asarray(ckpt["stats_mean"], dtype=np.float32),
        std=np.asarray(ckpt["stats_std"], dtype=np.float32),
    )
    attach_runtime_channel_stats(cfg, channel_names, stats)
    output_dir = ensure_dir(args.output or str(Path(cfg["output_dir"]) / "strong_event_error_profile"))
    edges = bin_edges_from_args(args.diameter_bins_km)

    dataset = NetCDFSequenceDataset(cfg["data"], args.split, channel_names, stats=stats)
    num_workers = int(cfg["data"].get("num_workers", 0))
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    lat, lon = normalized_coords(dataset.ds_sst)
    sample = dataset[0]["y"].numpy()
    height, width = sample.shape[-2:]
    area_grid = cell_area_grid_km2(lat, lon, (height, width))
    lat_grid = np.repeat(np.arange(height, dtype=np.float64)[:, None], width, axis=1)
    lon_grid = np.repeat(np.arange(width, dtype=np.float64)[None, :], height, axis=0)
    if lat is not None and lat.size == height:
        lat_grid = np.repeat(lat[:, None], width, axis=1)
    if lon is not None and lon.size == width:
        lon_grid = np.repeat(lon[None, :], height, axis=0)

    device = default_device()
    model = build_model(cfg, channel_names).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    pred_len = int(cfg["data"]["pred_len"])
    overall_sse = 0.0
    overall_pixels = 0.0
    event_type_sse = {event_type: 0.0 for event_type in EVENT_TYPES}
    event_type_pixels = {event_type: 0.0 for event_type in EVENT_TYPES}
    groups: Dict[str, Dict[Tuple[Any, ...], Dict[str, float]]] = {
        "by_event_type": defaultdict(init_accumulator),
        "by_lead": defaultdict(init_accumulator),
        "by_month": defaultdict(init_accumulator),
        "by_season": defaultdict(init_accumulator),
        "by_region": defaultdict(init_accumulator),
        "by_lead_month": defaultdict(init_accumulator),
        "by_lead_region": defaultdict(init_accumulator),
        "by_diameter": defaultdict(init_accumulator),
        "by_diameter_lead": defaultdict(init_accumulator),
        "by_diameter_month": defaultdict(init_accumulator),
        "large_by_lead_month": defaultdict(init_accumulator),
        "large_by_region": defaultdict(init_accumulator),
    }
    top_events_heap: List[Tuple[float, int, Dict[str, Any]]] = []
    map_stats = {
        event_type: {
            "sse": np.zeros((height, width), dtype=np.float64),
            "count": np.zeros((height, width), dtype=np.float64),
            "true_abs": np.zeros((height, width), dtype=np.float64),
            "pred_abs": np.zeros((height, width), dtype=np.float64),
            "same_sign": np.zeros((height, width), dtype=np.float64),
        }
        for event_type in EVENT_TYPES
    }

    with torch.no_grad():
        seen_samples = 0
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"diagnose strong-event error {args.split}")):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            last_sst = batch["last_sst"].to(device, non_blocking=True)

            if bool(getattr(model, "uses_batch_context", False)):
                pred = model(x, last_sst=last_sst, batch_context=_batch_context(batch, device))
            else:
                pred = model(x, last_sst=last_sst)
            pred = pred["pred"] if isinstance(pred, dict) else pred
            pred_metric, y_metric, last_metric = restore_sst_for_metrics(batch, pred, y, last_sst, device)
            err = pred_metric - y_metric
            mask_f = mask.to(dtype=err.dtype)
            overall_sse += float((err.square() * mask_f).sum().detach().cpu())
            overall_pixels += float(mask_f.sum().detach().cpu())

            pred_np = pred_metric.detach().cpu().numpy()
            target_np = y_metric.detach().cpu().numpy()
            last_np = last_metric.detach().cpu().numpy()
            err_np = err.detach().cpu().numpy()
            mask_np = mask.detach().cpu().numpy() > 0

            batch_size = int(target_np.shape[0])
            for b in range(batch_size):
                dataset_idx = seen_samples + b
                start = dataset.indices[dataset_idx]
                for lead_idx in range(pred_len):
                    target_date = pd.Timestamp(dataset.times[start + dataset.input_len + lead_idx])
                    month = int(target_date.month)
                    season = SEASON_BY_MONTH[month]
                    lead_day = int(lead_idx + 1)
                    valid = mask_np[b, lead_idx, 0]
                    if not valid.any():
                        continue
                    true_tendency = target_np[b, lead_idx, 0] - last_np[b, 0]
                    pred_tendency = pred_np[b, lead_idx, 0] - last_np[b, 0]
                    err_2d = err_np[b, lead_idx, 0]
                    event_masks = {
                        "strong_abs": valid & (np.abs(true_tendency) >= float(args.threshold)),
                        "strong_warming": valid & (true_tendency >= float(args.threshold)),
                        "strong_cooling": valid & (true_tendency <= -float(args.threshold)),
                    }
                    for event_type, event_mask in event_masks.items():
                        if event_mask.any():
                            event_type_sse[event_type] += float(np.square(err_2d[event_mask]).sum())
                            event_type_pixels[event_type] += float(event_mask.sum())
                            ms = map_stats[event_type]
                            ms["sse"][event_mask] += np.square(err_2d[event_mask])
                            ms["count"][event_mask] += 1.0
                            ms["true_abs"][event_mask] += np.abs(true_tendency[event_mask])
                            ms["pred_abs"][event_mask] += np.abs(pred_tendency[event_mask])
                            ms["same_sign"][event_mask] += (
                                np.sign(true_tendency[event_mask]) == np.sign(pred_tendency[event_mask])
                            ).astype(np.float64)

                        for ys, xs in label_components(event_mask, int(args.connectivity)):
                            if ys.size < int(args.min_cells):
                                continue
                            count = int(ys.size)
                            event_area = float(area_grid[ys, xs].sum())
                            diameter = float(2.0 * math.sqrt(max(event_area, 0.0) / math.pi))
                            diameter_bin = find_bin(diameter, edges)
                            diameter_bin_label = bin_label(edges, diameter_bin, "km")
                            centroid_lat = float(np.mean(lat_grid[ys, xs]))
                            centroid_lon = float(np.mean(lon_grid[ys, xs]))
                            region = region_label(centroid_lat, centroid_lon, float(args.lat_bin_size), float(args.lon_bin_size))
                            err_vals = err_2d[ys, xs].astype(np.float64)
                            true_vals = true_tendency[ys, xs].astype(np.float64)
                            pred_vals = pred_tendency[ys, xs].astype(np.float64)

                            keys_to_update = {
                                "by_event_type": (event_type,),
                                "by_lead": (event_type, lead_day),
                                "by_month": (event_type, month),
                                "by_season": (event_type, season),
                                "by_region": (event_type, region),
                                "by_lead_month": (event_type, lead_day, month),
                                "by_lead_region": (event_type, lead_day, region),
                                "by_diameter": (event_type, diameter_bin, diameter_bin_label),
                                "by_diameter_lead": (event_type, diameter_bin, diameter_bin_label, lead_day),
                                "by_diameter_month": (event_type, diameter_bin, diameter_bin_label, month),
                            }
                            if diameter >= float(args.large_event_km):
                                keys_to_update["large_by_lead_month"] = (event_type, lead_day, month)
                                keys_to_update["large_by_region"] = (event_type, region)
                            for group_name, key in keys_to_update.items():
                                update_accumulator(
                                    groups[group_name][key],
                                    count=count,
                                    area_km2=event_area,
                                    diameter_km=diameter,
                                    err_vals=err_vals,
                                    true_vals=true_vals,
                                    pred_vals=pred_vals,
                                )

                            true_abs_sum = float(np.abs(true_vals).sum())
                            pred_abs_sum = float(np.abs(pred_vals).sum())
                            same_sign_ratio = float((np.sign(true_vals) == np.sign(pred_vals)).sum() / count)
                            row = {
                                "sample_id": int(dataset_idx),
                                "target_date": str(target_date.date()),
                                "lead_day": lead_day,
                                "month": month,
                                "season": season,
                                "event_type": event_type,
                                "region": region,
                                "centroid_lat": centroid_lat,
                                "centroid_lon": centroid_lon,
                                "cell_count": count,
                                "area_km2": event_area,
                                "equivalent_diameter_km": diameter,
                                "diameter_bin": diameter_bin_label,
                                "sse": float(np.square(err_vals).sum()),
                                "rmse_C": math.sqrt(float(np.square(err_vals).sum()) / count),
                                "mae_C": float(np.abs(err_vals).sum() / count),
                                "bias_C": float(err_vals.mean()),
                                "mean_true_tendency_C": float(true_vals.mean()),
                                "mean_pred_tendency_C": float(pred_vals.mean()),
                                "mean_true_abs_tendency_C": true_abs_sum / count,
                                "mean_pred_abs_tendency_C": pred_abs_sum / count,
                                "pred_true_abs_tendency_ratio": pred_abs_sum / true_abs_sum if true_abs_sum > 0 else float("nan"),
                                "same_sign_ratio": same_sign_ratio,
                            }
                            push_top_event(top_events_heap, row, int(args.top_events))
            seen_samples += batch_size

    group_columns = {
        "by_event_type": ["event_type"],
        "by_lead": ["event_type", "lead_day"],
        "by_month": ["event_type", "month"],
        "by_season": ["event_type", "season"],
        "by_region": ["event_type", "region"],
        "by_lead_month": ["event_type", "lead_day", "month"],
        "by_lead_region": ["event_type", "lead_day", "region"],
        "by_diameter": ["event_type", "diameter_bin_index", "diameter_bin"],
        "by_diameter_lead": ["event_type", "diameter_bin_index", "diameter_bin", "lead_day"],
        "by_diameter_month": ["event_type", "diameter_bin_index", "diameter_bin", "month"],
        "large_by_lead_month": ["event_type", "lead_day", "month"],
        "large_by_region": ["event_type", "region"],
    }

    outputs: Dict[str, str] = {}
    finalized_groups: Dict[str, List[Dict[str, Any]]] = {}
    for group_name, accs in groups.items():
        rows = []
        cols = group_columns[group_name]
        for key, acc in accs.items():
            keys = dict(zip(cols, key))
            event_type = str(keys["event_type"])
            rows.append(finalize_row(keys, acc, overall_sse, event_type_sse[event_type]))
        rows.sort(key=lambda row: (str(row["event_type"]), -float(row["sse"])))
        finalized_groups[group_name] = rows
        out_path = output_dir / f"{group_name}.csv"
        write_csv(out_path, rows)
        outputs[group_name] = str(out_path)

    top_events = [item[2] for item in sorted(top_events_heap, key=lambda item: item[0], reverse=True)]
    top_path = output_dir / "top_event_components_by_sse.csv"
    write_csv(top_path, top_events)
    outputs["top_event_components_by_sse"] = str(top_path)

    maps_dir = output_dir / "maps"
    for event_type, ms in map_stats.items():
        count = ms["count"]
        rmse_map = np.full_like(count, np.nan, dtype=np.float64)
        ratio_map = np.full_like(count, np.nan, dtype=np.float64)
        same_sign_map = np.full_like(count, np.nan, dtype=np.float64)
        np.divide(ms["sse"], count, out=rmse_map, where=count > 0)
        rmse_map = np.sqrt(rmse_map)
        np.divide(ms["pred_abs"], ms["true_abs"], out=ratio_map, where=ms["true_abs"] > 0)
        np.divide(ms["same_sign"], count, out=same_sign_map, where=count > 0)
        save_map(maps_dir / f"{event_type}_rmse_map.png", rmse_map, f"{event_type} RMSE map")
        save_map(maps_dir / f"{event_type}_amplitude_ratio_map.png", ratio_map, f"{event_type} pred/true abs tendency")
        save_map(maps_dir / f"{event_type}_same_sign_map.png", same_sign_map, f"{event_type} same-sign ratio")
        np.save(maps_dir / f"{event_type}_rmse_map.npy", rmse_map)
        np.save(maps_dir / f"{event_type}_amplitude_ratio_map.npy", ratio_map)
        np.save(maps_dir / f"{event_type}_same_sign_map.npy", same_sign_map)
    outputs["maps_dir"] = str(maps_dir)

    event_type_rows = finalized_groups["by_event_type"]
    top_months = {}
    top_regions = {}
    top_large_regions = {}
    for event_type in EVENT_TYPES:
        month_rows = [row for row in finalized_groups["by_month"] if row["event_type"] == event_type]
        region_rows = [row for row in finalized_groups["by_region"] if row["event_type"] == event_type]
        large_region_rows = [row for row in finalized_groups["large_by_region"] if row["event_type"] == event_type]
        top_months[event_type] = sorted(month_rows, key=lambda row: row["sse"], reverse=True)[:5]
        top_regions[event_type] = sorted(region_rows, key=lambda row: row["sse"], reverse=True)[:8]
        top_large_regions[event_type] = sorted(large_region_rows, key=lambda row: row["sse"], reverse=True)[:8]

    report = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "threshold_C": float(args.threshold),
        "large_event_km": float(args.large_event_km),
        "overall": {
            "pixel_count": overall_pixels,
            "sse": overall_sse,
            "rmse_C": math.sqrt(overall_sse / overall_pixels) if overall_pixels > 0 else float("nan"),
        },
        "event_type_summary": event_type_rows,
        "top_months_by_sse": top_months,
        "top_regions_by_sse": top_regions,
        "top_large_event_regions_by_sse": top_large_regions,
        "outputs": outputs,
    }
    summary_path = output_dir / "strong_event_error_profile.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=json_default)
    outputs["summary_json"] = str(summary_path)

    print("\n========== STRONG EVENT ERROR PROFILE ==========")
    print(f"split: {args.split}")
    print(f"threshold: {float(args.threshold):.3f} C")
    print(f"overall RMSE: {report['overall']['rmse_C']:.4f} C")
    for event_type in EVENT_TYPES:
        row = next((r for r in event_type_rows if r["event_type"] == event_type), None)
        if row is None:
            continue
        print(
            f"{event_type}: RMSE={row['rmse_C']:.4f} C, "
            f"SSE_frac={row['overall_sse_fraction']:.3f}, "
            f"amp_ratio={row['pred_true_abs_tendency_ratio']:.3f}, "
            f"same_sign={row['same_sign_ratio']:.3f}, "
            f"under_amp_given_same_sign={row['same_sign_under_amp_ratio']:.3f}"
        )
        months = ", ".join(str(r["month"]) for r in top_months[event_type][:3])
        regions = "; ".join(str(r["region"]) for r in top_regions[event_type][:3])
        print(f"  top months: {months}")
        print(f"  top regions: {regions}")
    print(f"output: {output_dir}")
    print("================================================\n")


if __name__ == "__main__":
    main()

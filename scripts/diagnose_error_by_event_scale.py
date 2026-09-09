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
import torch
import xarray as xr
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
except Exception:  # pragma: no cover - fallback keeps the script usable without scipy.
    ndi = None


EARTH_RADIUS_KM = 6371.0
EVENT_TYPES = ("strong_abs", "strong_warming", "strong_cooling")


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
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


def bin_label(edges: Sequence[float], idx: int, unit: str) -> str:
    left, right = edges[idx], edges[idx + 1]
    if math.isinf(right):
        return f">={left:g}{unit}"
    return f"{left:g}-{right:g}{unit}"


def find_bin(value: float, edges: Sequence[float]) -> int:
    for idx in range(len(edges) - 1):
        left, right = edges[idx], edges[idx + 1]
        if value >= left and value < right:
            return idx
    return len(edges) - 2


def normalized_coords(ds: xr.Dataset) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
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
        "true_abs_tendency_sum": 0.0,
        "pred_abs_tendency_sum": 0.0,
        "same_sign_count": 0.0,
        "diameter_sum": 0.0,
        "diameter_min": float("inf"),
        "diameter_max": 0.0,
        "event_area_sum": 0.0,
        "event_area_min": float("inf"),
        "event_area_max": 0.0,
    }


def update_accumulator(
    acc: Dict[str, float],
    *,
    count: int,
    event_area_km2: float,
    diameter_km: float,
    sse: float,
    sae: float,
    bias: float,
    true_abs_tendency_sum: float,
    pred_abs_tendency_sum: float,
    same_sign_count: int,
) -> None:
    acc["event_count"] += 1.0
    acc["pixel_count"] += float(count)
    acc["area_km2"] += float(event_area_km2)
    acc["sse"] += float(sse)
    acc["sae"] += float(sae)
    acc["bias_sum"] += float(bias)
    acc["true_abs_tendency_sum"] += float(true_abs_tendency_sum)
    acc["pred_abs_tendency_sum"] += float(pred_abs_tendency_sum)
    acc["same_sign_count"] += float(same_sign_count)
    acc["diameter_sum"] += float(diameter_km)
    acc["diameter_min"] = min(float(acc["diameter_min"]), float(diameter_km))
    acc["diameter_max"] = max(float(acc["diameter_max"]), float(diameter_km))
    acc["event_area_sum"] += float(event_area_km2)
    acc["event_area_min"] = min(float(acc["event_area_min"]), float(event_area_km2))
    acc["event_area_max"] = max(float(acc["event_area_max"]), float(event_area_km2))


def finalize_row(
    keys: Dict[str, Any],
    acc: Dict[str, float],
    *,
    overall_sse: float,
    event_type_sse: float,
) -> Dict[str, Any]:
    pixel_count = float(acc["pixel_count"])
    event_count = float(acc["event_count"])
    sse = float(acc["sse"])
    true_abs = float(acc["true_abs_tendency_sum"])
    pred_abs = float(acc["pred_abs_tendency_sum"])
    return {
        **keys,
        "event_count": int(event_count),
        "pixel_count": pixel_count,
        "area_km2": float(acc["area_km2"]),
        "sse": sse,
        "sae": float(acc["sae"]),
        "rmse_C": math.sqrt(sse / pixel_count) if pixel_count > 0 else float("nan"),
        "mae_C": float(acc["sae"]) / pixel_count if pixel_count > 0 else float("nan"),
        "bias_C": float(acc["bias_sum"]) / pixel_count if pixel_count > 0 else float("nan"),
        "mean_true_abs_tendency_C": true_abs / pixel_count if pixel_count > 0 else float("nan"),
        "mean_pred_abs_tendency_C": pred_abs / pixel_count if pixel_count > 0 else float("nan"),
        "pred_true_abs_tendency_ratio": pred_abs / true_abs if true_abs > 0 else float("nan"),
        "same_sign_ratio": float(acc["same_sign_count"]) / pixel_count if pixel_count > 0 else float("nan"),
        "mean_event_diameter_km": float(acc["diameter_sum"]) / event_count if event_count > 0 else float("nan"),
        "min_event_diameter_km": float(acc["diameter_min"]) if math.isfinite(acc["diameter_min"]) else float("nan"),
        "max_event_diameter_km": float(acc["diameter_max"]) if event_count > 0 else float("nan"),
        "mean_event_area_km2": float(acc["event_area_sum"]) / event_count if event_count > 0 else float("nan"),
        "min_event_area_km2": float(acc["event_area_min"]) if math.isfinite(acc["event_area_min"]) else float("nan"),
        "max_event_area_km2": float(acc["event_area_max"]) if event_count > 0 else float("nan"),
        "overall_sse_fraction": sse / overall_sse if overall_sse > 0 else float("nan"),
        "event_type_sse_fraction": sse / event_type_sse if event_type_sse > 0 else float("nan"),
    }


def save_bar(path: Path, rows: List[Dict[str, Any]], event_type: str, metric: str, title: str, ylabel: str) -> None:
    selected = [row for row in rows if row["event_type"] == event_type and row["lead_day"] == "all"]
    if not selected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = sorted(selected, key=lambda row: float(row["bin_left_km"]))
    labels = [row["bin_label"] for row in selected]
    values = [float(row[metric]) for row in selected]
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Equivalent diameter bin")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_lead_curve(path: Path, rows: List[Dict[str, Any]], event_type: str, metric: str, title: str, ylabel: str) -> None:
    selected = [row for row in rows if row["event_type"] == event_type and row["lead_day"] != "all"]
    if not selected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    bins = sorted({row["bin_label"] for row in selected}, key=lambda label: next(r["bin_left_km"] for r in selected if r["bin_label"] == label))
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for label in bins:
        bin_rows = sorted([row for row in selected if row["bin_label"] == label], key=lambda row: int(row["lead_day"]))
        ax.plot([int(row["lead_day"]) for row in bin_rows], [float(row[metric]) for row in bin_rows], marker="o", linewidth=1.5, label=label)
    ax.set_title(title)
    ax.set_xlabel("Lead day")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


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
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-events-csv", type=int, default=300000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt = load_checkpoint(args.checkpoint)
    channel_names = ckpt.get("channel_names", build_channel_names(cfg))
    stats = ChannelStats(
        mean=np.asarray(ckpt["stats_mean"], dtype=np.float32),
        std=np.asarray(ckpt["stats_std"], dtype=np.float32),
    )
    attach_runtime_channel_stats(cfg, channel_names, stats)
    output_dir = ensure_dir(args.output or str(Path(cfg["output_dir"]) / "event_scale_error_diagnosis"))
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

    device = default_device()
    model = build_model(cfg, channel_names).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    pred_len = int(cfg["data"]["pred_len"])
    accum: Dict[Tuple[str, str, int], Dict[str, float]] = defaultdict(init_accumulator)
    event_type_sse = {event_type: 0.0 for event_type in EVENT_TYPES}
    event_type_pixels = {event_type: 0.0 for event_type in EVENT_TYPES}
    overall_sse = 0.0
    overall_pixels = 0.0
    event_rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        seen_samples = 0
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"diagnose event-scale error {args.split}")):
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
                sample_id = seen_samples + b
                for lead_idx in range(pred_len):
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
                        for ys, xs in label_components(event_mask, int(args.connectivity)):
                            if ys.size < int(args.min_cells):
                                continue
                            count = int(ys.size)
                            event_area = float(area_grid[ys, xs].sum())
                            diameter = float(2.0 * math.sqrt(max(event_area, 0.0) / math.pi))
                            bin_idx = find_bin(diameter, edges)
                            label = bin_label(edges, bin_idx, "km")
                            pixels_err = err_2d[ys, xs].astype(np.float64)
                            true_vals = true_tendency[ys, xs].astype(np.float64)
                            pred_vals = pred_tendency[ys, xs].astype(np.float64)
                            sse = float(np.square(pixels_err).sum())
                            sae = float(np.abs(pixels_err).sum())
                            bias = float(pixels_err.sum())
                            true_abs_sum = float(np.abs(true_vals).sum())
                            pred_abs_sum = float(np.abs(pred_vals).sum())
                            same_sign = int((np.sign(true_vals) == np.sign(pred_vals)).sum())
                            for lead_key in ("all", str(lead_idx + 1)):
                                update_accumulator(
                                    accum[(event_type, lead_key, bin_idx)],
                                    count=count,
                                    event_area_km2=event_area,
                                    diameter_km=diameter,
                                    sse=sse,
                                    sae=sae,
                                    bias=bias,
                                    true_abs_tendency_sum=true_abs_sum,
                                    pred_abs_tendency_sum=pred_abs_sum,
                                    same_sign_count=same_sign,
                                )
                            if len(event_rows) < int(args.max_events_csv):
                                event_rows.append(
                                    {
                                        "sample_id": int(sample_id),
                                        "lead_day": int(lead_idx + 1),
                                        "event_type": event_type,
                                        "bin_label": label,
                                        "cell_count": count,
                                        "area_km2": event_area,
                                        "equivalent_diameter_km": diameter,
                                        "sse": sse,
                                        "sae": sae,
                                        "rmse_C": math.sqrt(sse / count) if count > 0 else float("nan"),
                                        "mae_C": sae / count if count > 0 else float("nan"),
                                        "mean_true_abs_tendency_C": true_abs_sum / count if count > 0 else float("nan"),
                                        "mean_pred_abs_tendency_C": pred_abs_sum / count if count > 0 else float("nan"),
                                        "pred_true_abs_tendency_ratio": pred_abs_sum / true_abs_sum if true_abs_sum > 0 else float("nan"),
                                        "same_sign_ratio": same_sign / count if count > 0 else float("nan"),
                                    }
                                )
            seen_samples += batch_size

    summary_rows: List[Dict[str, Any]] = []
    for event_type in EVENT_TYPES:
        for lead_key in ["all"] + [str(i) for i in range(1, pred_len + 1)]:
            for bin_idx in range(len(edges) - 1):
                acc = accum.get((event_type, lead_key, bin_idx), init_accumulator())
                summary_rows.append(
                    finalize_row(
                        {
                            "event_type": event_type,
                            "lead_day": "all" if lead_key == "all" else int(lead_key),
                            "bin_index": int(bin_idx),
                            "bin_label": bin_label(edges, bin_idx, "km"),
                            "bin_left_km": float(edges[bin_idx]),
                            "bin_right_km": None if math.isinf(edges[bin_idx + 1]) else float(edges[bin_idx + 1]),
                        },
                        acc,
                        overall_sse=overall_sse,
                        event_type_sse=event_type_sse[event_type],
                    )
                )

    event_type_rows = []
    for event_type in EVENT_TYPES:
        pixels = float(event_type_pixels[event_type])
        sse = float(event_type_sse[event_type])
        event_type_rows.append(
            {
                "event_type": event_type,
                "pixel_count": pixels,
                "sse": sse,
                "rmse_C": math.sqrt(sse / pixels) if pixels > 0 else float("nan"),
                "overall_sse_fraction": sse / overall_sse if overall_sse > 0 else float("nan"),
            }
        )

    write_csv(output_dir / "event_scale_error_summary.csv", summary_rows)
    write_csv(output_dir / "event_type_error_summary.csv", event_type_rows)
    write_csv(output_dir / "event_components_error.csv", event_rows)

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    for event_type in EVENT_TYPES:
        save_bar(
            plots_dir / f"{event_type}_sse_fraction_by_diameter.png",
            summary_rows,
            event_type,
            "event_type_sse_fraction",
            f"{event_type}: SSE Contribution By Event Diameter",
            "Fraction of event-type SSE",
        )
        save_bar(
            plots_dir / f"{event_type}_rmse_by_diameter.png",
            summary_rows,
            event_type,
            "rmse_C",
            f"{event_type}: RMSE By Event Diameter",
            "RMSE (C)",
        )
        save_bar(
            plots_dir / f"{event_type}_amplitude_ratio_by_diameter.png",
            summary_rows,
            event_type,
            "pred_true_abs_tendency_ratio",
            f"{event_type}: Predicted/True Tendency Amplitude By Event Diameter",
            "Pred abs tendency / true abs tendency",
        )
        save_lead_curve(
            plots_dir / f"{event_type}_sse_fraction_by_lead_and_diameter.png",
            summary_rows,
            event_type,
            "event_type_sse_fraction",
            f"{event_type}: SSE Fraction By Lead And Diameter",
            "Fraction of event-type SSE",
        )

    top_sse_bins = {}
    for event_type in EVENT_TYPES:
        rows = [row for row in summary_rows if row["event_type"] == event_type and row["lead_day"] == "all"]
        rows.sort(key=lambda row: row["event_type_sse_fraction"], reverse=True)
        top_sse_bins[event_type] = rows[:5]

    report = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "threshold_C": float(args.threshold),
        "connectivity": int(args.connectivity),
        "min_cells": int(args.min_cells),
        "diameter_bins_km": [None if math.isinf(x) else float(x) for x in edges],
        "overall": {
            "pixel_count": overall_pixels,
            "sse": overall_sse,
            "rmse_C": math.sqrt(overall_sse / overall_pixels) if overall_pixels > 0 else float("nan"),
        },
        "event_type_summary": event_type_rows,
        "top_sse_bins": top_sse_bins,
        "outputs": {
            "event_scale_error_summary": str(output_dir / "event_scale_error_summary.csv"),
            "event_type_error_summary": str(output_dir / "event_type_error_summary.csv"),
            "event_components_error": str(output_dir / "event_components_error.csv"),
            "plots_dir": str(plots_dir),
        },
    }
    with open(output_dir / "event_scale_error_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=json_default)

    print("\n========== EVENT-SCALE ERROR DIAGNOSIS ==========")
    print(f"split: {args.split}")
    print(f"threshold: {float(args.threshold):.3f} C")
    print(f"overall RMSE: {report['overall']['rmse_C']:.4f} C")
    for event_type in EVENT_TYPES:
        event_row = next(row for row in event_type_rows if row["event_type"] == event_type)
        print(
            f"{event_type}: RMSE={event_row['rmse_C']:.4f} C, "
            f"overall_sse_fraction={event_row['overall_sse_fraction']:.3f}"
        )
        pieces = []
        for row in top_sse_bins[event_type][:3]:
            pieces.append(f"{row['bin_label']}:{row['event_type_sse_fraction']:.3f}")
        print("  top SSE bins: " + ", ".join(pieces))
    print(f"output: {output_dir}")
    print("================================================\n")


if __name__ == "__main__":
    main()

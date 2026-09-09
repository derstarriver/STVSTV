from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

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


EVENT_TYPES = ("all", "strong_abs", "strong_warming", "strong_cooling")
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

PROXY_BINS: Dict[str, List[float]] = {
    "speed": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, float("inf")],
    "speed_domain_anom": [float("-inf"), -6.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0, float("inf")],
    "speed_tendency": [float("-inf"), -6.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0, float("inf")],
    "cumulative_speed": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, float("inf")],
    "stress_proxy": [0.0, 4.0, 16.0, 36.0, 64.0, 100.0, 144.0, 225.0, 400.0, float("inf")],
    "cumulative_stress": [0.0, 4.0, 16.0, 36.0, 64.0, 100.0, 144.0, 225.0, 400.0, float("inf")],
    "curl_abs_per_100km": [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 20.0, float("inf")],
    "div_abs_per_100km": [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 20.0, float("inf")],
}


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


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def parse_lead_set(expr: str, pred_len: int) -> List[int]:
    leads = set()
    for raw_token in expr.split(","):
        token = raw_token.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"Invalid lead range {token!r}.")
            leads.update(range(start, end + 1))
        else:
            leads.add(int(token))
    bad = sorted(lead for lead in leads if lead < 1 or lead > pred_len)
    if bad:
        raise ValueError(f"Lead days out of range 1..{pred_len}: {bad}")
    return sorted(leads)


def parse_mask_spec(spec: str, pred_len: int) -> Tuple[str, List[int]]:
    raw = spec.strip()
    if not raw:
        raise ValueError("Empty mask spec.")
    normalized = raw.lower().replace(" ", "").replace("day", "")
    all_leads = list(range(1, pred_len + 1))
    if normalized in {"full", "all", "keepall"}:
        return "full", all_leads
    if normalized in {"none", "zero", "nofuture", "dropall"}:
        return "none", []
    if normalized.startswith("keep:"):
        keep = parse_lead_set(normalized.split(":", 1)[1], pred_len)
        return f"keep_{'_'.join(map(str, keep))}", keep
    if normalized.startswith("drop:"):
        drop = set(parse_lead_set(normalized.split(":", 1)[1], pred_len))
        keep = [lead for lead in all_leads if lead not in drop]
        return f"drop_{'_'.join(map(str, sorted(drop)))}", keep
    match = re.fullmatch(r"(?:only|single|d)(\d+)", normalized)
    if match:
        lead = int(match.group(1))
        return f"only{lead}", parse_lead_set(str(lead), pred_len)
    match = re.fullmatch(r"prefix(\d+)", normalized)
    if match:
        n = min(int(match.group(1)), pred_len)
        keep = list(range(1, n + 1))
        return f"prefix{n}", keep
    match = re.fullmatch(r"(?:suffix|late)(\d+)", normalized)
    if match:
        n = min(int(match.group(1)), pred_len)
        keep = list(range(pred_len - n + 1, pred_len + 1))
        return f"suffix{n}", keep
    if re.fullmatch(r"\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*", normalized):
        keep = parse_lead_set(normalized, pred_len)
        return f"keep_{'_'.join(map(str, keep))}", keep
    raise ValueError(f"Unsupported mask spec {spec!r}. Examples: full, none, prefix5, keep:1-5, drop:6-7.")


def future_mask_tensor(keep_leads: Sequence[int], pred_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    mask = torch.zeros((pred_len,), device=device, dtype=dtype)
    if keep_leads:
        indices = torch.tensor([lead - 1 for lead in keep_leads], device=device, dtype=torch.long)
        mask[indices] = 1.0
    return mask[None, :, None, None, None]


def masked_context(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    keep_leads: Sequence[int],
    pred_len: int,
) -> Dict[str, torch.Tensor]:
    context = _batch_context(batch, device)
    if "future_forcing" not in context:
        raise ValueError("This diagnostic requires batch['future_forcing']; set data.return_future_forcing_channels.")
    future = context["future_forcing"].clone()
    future = future * future_mask_tensor(keep_leads, pred_len, future.device, future.dtype)
    context["future_forcing"] = future
    return context


def model_forward(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    keep_leads: Sequence[int],
    pred_len: int,
) -> torch.Tensor:
    x = batch["x"].to(device, non_blocking=True)
    last_sst = batch["last_sst"].to(device, non_blocking=True)
    if not bool(getattr(model, "uses_batch_context", False)):
        raise ValueError("Future wind mechanism diagnostic requires a model that consumes batch_context.")
    out = model(x, last_sst=last_sst, batch_context=masked_context(batch, device, keep_leads, pred_len))
    return out["pred"] if isinstance(out, dict) else out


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


def event_region(event_type: str, valid: np.ndarray, true_tendency: np.ndarray, threshold: float) -> np.ndarray:
    if event_type == "all":
        return valid
    if event_type == "strong_abs":
        return valid & (np.abs(true_tendency) >= threshold)
    if event_type == "strong_warming":
        return valid & (true_tendency >= threshold)
    if event_type == "strong_cooling":
        return valid & (true_tendency <= -threshold)
    raise ValueError(f"Unknown event_type={event_type}.")


def init_acc() -> Dict[str, float]:
    return {
        "count": 0.0,
        "base_sse": 0.0,
        "oracle_sse": 0.0,
        "improved_count": 0.0,
        "true_abs": 0.0,
        "base_pred_abs": 0.0,
        "oracle_pred_abs": 0.0,
        "oracle_same_sign": 0.0,
        "base_same_sign": 0.0,
    }


def update_acc(
    acc: Dict[str, float],
    base_err: np.ndarray,
    oracle_err: np.ndarray,
    true_tendency: np.ndarray,
    base_tendency: np.ndarray,
    oracle_tendency: np.ndarray,
) -> None:
    if base_err.size == 0:
        return
    base_err = np.asarray(base_err, dtype=np.float64)
    oracle_err = np.asarray(oracle_err, dtype=np.float64)
    true_tendency = np.asarray(true_tendency, dtype=np.float64)
    base_tendency = np.asarray(base_tendency, dtype=np.float64)
    oracle_tendency = np.asarray(oracle_tendency, dtype=np.float64)
    base_sq = np.square(base_err)
    oracle_sq = np.square(oracle_err)
    true_abs = np.abs(true_tendency)
    acc["count"] += float(base_err.size)
    acc["base_sse"] += float(base_sq.sum())
    acc["oracle_sse"] += float(oracle_sq.sum())
    acc["improved_count"] += float((oracle_sq < base_sq).sum())
    acc["true_abs"] += float(true_abs.sum())
    acc["base_pred_abs"] += float(np.abs(base_tendency).sum())
    acc["oracle_pred_abs"] += float(np.abs(oracle_tendency).sum())
    acc["base_same_sign"] += float((np.sign(true_tendency) == np.sign(base_tendency)).sum())
    acc["oracle_same_sign"] += float((np.sign(true_tendency) == np.sign(oracle_tendency)).sum())


def finalize_acc(keys: Dict[str, Any], acc: Dict[str, float]) -> Dict[str, Any]:
    count = acc["count"]
    base_sse = acc["base_sse"]
    oracle_sse = acc["oracle_sse"]
    reduction = base_sse - oracle_sse
    true_abs = acc["true_abs"]
    return {
        **keys,
        "count": count,
        "base_sse": base_sse,
        "oracle_sse": oracle_sse,
        "error_reduction_sse": reduction,
        "relative_sse_reduction": reduction / base_sse if base_sse > 0 else float("nan"),
        "mean_error_reduction": reduction / count if count > 0 else float("nan"),
        "base_rmse_C": math.sqrt(base_sse / count) if count > 0 else float("nan"),
        "oracle_rmse_C": math.sqrt(oracle_sse / count) if count > 0 else float("nan"),
        "improved_fraction": acc["improved_count"] / count if count > 0 else float("nan"),
        "base_amp_ratio": acc["base_pred_abs"] / true_abs if true_abs > 0 else float("nan"),
        "oracle_amp_ratio": acc["oracle_pred_abs"] / true_abs if true_abs > 0 else float("nan"),
        "base_same_sign": acc["base_same_sign"] / count if count > 0 else float("nan"),
        "oracle_same_sign": acc["oracle_same_sign"] / count if count > 0 else float("nan"),
    }


def update_corr(acc: Dict[str, float], proxy: np.ndarray, reduction: np.ndarray) -> None:
    if proxy.size == 0:
        return
    x = np.asarray(proxy, dtype=np.float64)
    y = np.asarray(reduction, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if not valid.any():
        return
    x = x[valid]
    y = y[valid]
    acc["count"] += float(x.size)
    acc["sum_x"] += float(x.sum())
    acc["sum_y"] += float(y.sum())
    acc["sum_x2"] += float(np.square(x).sum())
    acc["sum_y2"] += float(np.square(y).sum())
    acc["sum_xy"] += float((x * y).sum())


def finalize_corr(keys: Dict[str, Any], acc: Dict[str, float]) -> Dict[str, Any]:
    n = acc["count"]
    if n <= 1:
        corr = float("nan")
    else:
        cov = acc["sum_xy"] - acc["sum_x"] * acc["sum_y"] / n
        var_x = acc["sum_x2"] - acc["sum_x"] * acc["sum_x"] / n
        var_y = acc["sum_y2"] - acc["sum_y"] * acc["sum_y"] / n
        corr = cov / math.sqrt(var_x * var_y) if var_x > 0 and var_y > 0 else float("nan")
    return {
        **keys,
        "count": n,
        "pearson_corr_proxy_error_reduction": corr,
        "proxy_mean": acc["sum_x"] / n if n > 0 else float("nan"),
        "error_reduction_mean": acc["sum_y"] / n if n > 0 else float("nan"),
    }


def bin_label(edges: Sequence[float], index: int) -> str:
    left = edges[index]
    right = edges[index + 1]
    left_s = "-inf" if math.isinf(left) and left < 0 else f"{left:g}"
    right_s = "inf" if math.isinf(right) and right > 0 else f"{right:g}"
    return f"{left_s}_{right_s}"


def update_proxy_bins(
    groups: Dict[Tuple[Any, ...], Dict[str, float]],
    proxy_name: str,
    proxy_values: np.ndarray,
    edges: Sequence[float],
    event_type: str,
    event_mask: np.ndarray,
    lead_day: int,
    base_err: np.ndarray,
    oracle_err: np.ndarray,
    true_tendency: np.ndarray,
    base_tendency: np.ndarray,
    oracle_tendency: np.ndarray,
) -> None:
    selected = event_mask & np.isfinite(proxy_values)
    if not selected.any():
        return
    clipped = np.digitize(proxy_values[selected], np.asarray(edges[1:-1], dtype=np.float64), right=False)
    base_selected = base_err[selected]
    oracle_selected = oracle_err[selected]
    true_selected = true_tendency[selected]
    base_tendency_selected = base_tendency[selected]
    oracle_tendency_selected = oracle_tendency[selected]
    for idx in np.unique(clipped):
        bin_region = clipped == idx
        label = bin_label(edges, idx)
        update_acc(
            groups[(event_type, proxy_name, label, lead_day)],
            base_selected[bin_region],
            oracle_selected[bin_region],
            true_selected[bin_region],
            base_tendency_selected[bin_region],
            oracle_tendency_selected[bin_region],
        )


def normalized_coords(dataset: NetCDFSequenceDataset) -> Tuple[np.ndarray | None, np.ndarray | None]:
    ds = dataset.ds_sst
    lat_name = _lat_coord(ds)
    lon_name = _lon_coord(ds)
    lat = None if lat_name is None else np.asarray(ds[lat_name].values, dtype=np.float64)
    lon = None if lon_name is None else np.asarray(ds[lon_name].values, dtype=np.float64)
    if lat is not None and lat.size > 1 and lat[0] > lat[-1]:
        lat = lat[::-1]
    return lat, lon


def region_label(lat_value: float, lon_value: float, lat_bin_size: float, lon_bin_size: float) -> str:
    lat_left = math.floor(lat_value / lat_bin_size) * lat_bin_size
    lon_left = math.floor(lon_value / lon_bin_size) * lon_bin_size
    return f"{lat_left:g}-{lat_left + lat_bin_size:g}N,{lon_left:g}-{lon_left + lon_bin_size:g}E"


def lat_lon_grids(lat: np.ndarray | None, lon: np.ndarray | None, height: int, width: int) -> Tuple[np.ndarray, np.ndarray]:
    lat_grid = np.repeat(np.arange(height, dtype=np.float64)[:, None], width, axis=1)
    lon_grid = np.repeat(np.arange(width, dtype=np.float64)[None, :], height, axis=0)
    if lat is not None and lat.size == height:
        lat_grid = np.repeat(lat[:, None], width, axis=1)
    if lon is not None and lon.size == width:
        lon_grid = np.repeat(lon[None, :], height, axis=0)
    return lat_grid, lon_grid


def derivative_scales_km(lat: np.ndarray | None, lon: np.ndarray | None, height: int, width: int) -> Tuple[np.ndarray, float]:
    if lat is None or lon is None or lat.size < 2 or lon.size < 2:
        return np.ones((height, 1), dtype=np.float64), 1.0
    dlat = float(np.nanmedian(np.abs(np.diff(lat))))
    dlon = float(np.nanmedian(np.abs(np.diff(lon))))
    dy_km = max(dlat * 111.0, 1e-6)
    dx_by_row = np.maximum(dlon * 111.0 * np.cos(np.radians(lat)), 1e-6)
    return dx_by_row[:, None], dy_km


def wind_proxies(
    future: np.ndarray,
    valid: np.ndarray,
    dx_by_row: np.ndarray,
    dy_km: float,
) -> Dict[str, np.ndarray]:
    u = future[:, :, 0]
    v = future[:, :, 1]
    speed = np.sqrt(u * u + v * v + 1e-6)
    stress = speed * speed
    cumulative_speed = np.cumsum(speed, axis=1) / np.arange(1, speed.shape[1] + 1, dtype=np.float32)[None, :, None, None]
    cumulative_stress = np.cumsum(stress, axis=1) / np.arange(1, stress.shape[1] + 1, dtype=np.float32)[None, :, None, None]
    prev_speed = np.concatenate([speed[:, :1], speed[:, :-1]], axis=1)
    speed_tendency = speed - prev_speed

    valid2 = valid[:, :, 0]
    speed_domain_anom = np.zeros_like(speed)
    for b in range(speed.shape[0]):
        for lead_idx in range(speed.shape[1]):
            region = valid2[b, lead_idx]
            if region.any():
                speed_domain_anom[b, lead_idx] = speed[b, lead_idx] - float(np.nanmean(speed[b, lead_idx][region]))

    du_dy = np.gradient(u, dy_km, axis=-2)
    dv_dy = np.gradient(v, dy_km, axis=-2)
    du_dx = np.gradient(u, axis=-1) / dx_by_row[None, None, :, :]
    dv_dx = np.gradient(v, axis=-1) / dx_by_row[None, None, :, :]
    curl_abs = np.abs(dv_dx - du_dy) * 100.0
    div_abs = np.abs(du_dx + dv_dy) * 100.0
    direction_deg = (np.degrees(np.arctan2(v, u)) + 360.0) % 360.0

    return {
        "speed": speed,
        "speed_domain_anom": speed_domain_anom,
        "speed_tendency": speed_tendency,
        "cumulative_speed": cumulative_speed,
        "stress_proxy": stress,
        "cumulative_stress": cumulative_stress,
        "curl_abs_per_100km": curl_abs,
        "div_abs_per_100km": div_abs,
        "direction_deg": direction_deg,
    }


def direction_sector(angle_deg: np.ndarray) -> np.ndarray:
    labels = np.asarray(["E", "NE", "N", "NW", "W", "SW", "S", "SE"], dtype=object)
    sector = np.floor(((angle_deg + 22.5) % 360.0) / 45.0).astype(np.int64)
    return labels[sector]


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose why future wind oracle improves SST prediction.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--base-mask", default="none", help="Reference future wind mask, usually none.")
    parser.add_argument("--oracle-mask", default="full", help="Oracle future wind mask, e.g. full or keep:1-5.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--lat-bin-size", type=float, default=5.0)
    parser.add_argument("--lon-bin-size", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt = load_checkpoint(args.checkpoint)
    channel_names = ckpt.get("channel_names", build_channel_names(cfg))
    stats = ChannelStats(
        mean=np.asarray(ckpt["stats_mean"], dtype=np.float32),
        std=np.asarray(ckpt["stats_std"], dtype=np.float32),
    )
    attach_runtime_channel_stats(cfg, channel_names, stats)
    pred_len = int(cfg["data"]["pred_len"])
    base_name, base_keep = parse_mask_spec(args.base_mask, pred_len)
    oracle_name, oracle_keep = parse_mask_spec(args.oracle_mask, pred_len)
    output_dir = ensure_dir(args.output or str(Path(cfg["output_dir"]) / f"future_wind_mechanism_{base_name}_to_{oracle_name}"))

    dataset = NetCDFSequenceDataset(cfg["data"], args.split, channel_names, stats=stats)
    num_workers = int(cfg["data"].get("num_workers", 0) if args.num_workers is None else args.num_workers)
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size or cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    lat, lon = normalized_coords(dataset)
    sample = dataset[0]["mask"]
    height, width = int(sample.shape[-2]), int(sample.shape[-1])
    lat_grid, lon_grid = lat_lon_grids(lat, lon, height, width)
    dx_by_row, dy_km = derivative_scales_km(lat, lon, height, width)

    device = default_device()
    model = build_model(cfg, channel_names).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    groups: Dict[str, Dict[Tuple[Any, ...], Dict[str, float]]] = {
        "by_event": defaultdict(init_acc),
        "by_lead": defaultdict(init_acc),
        "by_month": defaultdict(init_acc),
        "by_season": defaultdict(init_acc),
        "by_region": defaultdict(init_acc),
        "by_event_lead": defaultdict(init_acc),
        "by_event_month": defaultdict(init_acc),
        "by_proxy_bin": defaultdict(init_acc),
        "by_proxy_lead_bin": defaultdict(init_acc),
        "by_direction": defaultdict(init_acc),
    }
    corr_groups: Dict[Tuple[Any, ...], Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    top_rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        seen_samples = 0
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"diagnose future wind mechanism {args.split}")):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            last_sst = batch["last_sst"].to(device, non_blocking=True)
            pred_base = model_forward(model, batch, device, base_keep, pred_len)
            pred_oracle = model_forward(model, batch, device, oracle_keep, pred_len)
            pred_base_metric, y_metric, last_metric = restore_sst_for_metrics(batch, pred_base, y, last_sst, device)
            pred_oracle_metric, _, _ = restore_sst_for_metrics(batch, pred_oracle, y, last_sst, device)

            target_np = y_metric.detach().cpu().numpy()
            last_np = last_metric.detach().cpu().numpy()
            base_np = pred_base_metric.detach().cpu().numpy()
            oracle_np = pred_oracle_metric.detach().cpu().numpy()
            base_err_np = (pred_base_metric - y_metric).detach().cpu().numpy()
            oracle_err_np = (pred_oracle_metric - y_metric).detach().cpu().numpy()
            valid_np = mask.detach().cpu().numpy() > 0
            future_np = batch["future_forcing"].detach().cpu().numpy()
            proxies = wind_proxies(future_np, valid_np, dx_by_row, dy_km)

            batch_size = int(target_np.shape[0])
            for b in range(batch_size):
                dataset_idx = seen_samples + b
                start = int(dataset.indices[dataset_idx])
                init_date = pd.Timestamp(dataset.times[start + dataset.input_len - 1])
                for lead_idx in range(pred_len):
                    lead_day = int(lead_idx + 1)
                    target_date = pd.Timestamp(dataset.times[start + dataset.input_len + lead_idx])
                    month = int(target_date.month)
                    season = SEASON_BY_MONTH[month]
                    valid = valid_np[b, lead_idx, 0]
                    if not valid.any():
                        continue
                    target = target_np[b, lead_idx, 0]
                    last = last_np[b, 0]
                    base_pred = base_np[b, lead_idx, 0]
                    oracle_pred = oracle_np[b, lead_idx, 0]
                    true_tendency = target - last
                    base_tendency = base_pred - last
                    oracle_tendency = oracle_pred - last
                    base_err = base_err_np[b, lead_idx, 0]
                    oracle_err = oracle_err_np[b, lead_idx, 0]
                    reduction = np.square(base_err) - np.square(oracle_err)

                    sample_strong_reduction = 0.0
                    sample_strong_count = 0.0
                    for event_type in EVENT_TYPES:
                        region = event_region(event_type, valid, true_tendency, float(args.threshold))
                        if not region.any():
                            continue
                        if event_type == "strong_abs":
                            sample_strong_reduction = float(np.sum(reduction[region]))
                            sample_strong_count = float(region.sum())
                        update_acc(
                            groups["by_event"][(event_type,)],
                            base_err[region],
                            oracle_err[region],
                            true_tendency[region],
                            base_tendency[region],
                            oracle_tendency[region],
                        )
                        update_acc(
                            groups["by_lead"][(event_type, lead_day)],
                            base_err[region],
                            oracle_err[region],
                            true_tendency[region],
                            base_tendency[region],
                            oracle_tendency[region],
                        )
                        update_acc(
                            groups["by_month"][(event_type, month)],
                            base_err[region],
                            oracle_err[region],
                            true_tendency[region],
                            base_tendency[region],
                            oracle_tendency[region],
                        )
                        update_acc(
                            groups["by_season"][(event_type, season)],
                            base_err[region],
                            oracle_err[region],
                            true_tendency[region],
                            base_tendency[region],
                            oracle_tendency[region],
                        )
                        update_acc(
                            groups["by_event_lead"][(event_type, lead_day)],
                            base_err[region],
                            oracle_err[region],
                            true_tendency[region],
                            base_tendency[region],
                            oracle_tendency[region],
                        )
                        update_acc(
                            groups["by_event_month"][(event_type, month)],
                            base_err[region],
                            oracle_err[region],
                            true_tendency[region],
                            base_tendency[region],
                            oracle_tendency[region],
                        )

                        for proxy_name, edges in PROXY_BINS.items():
                            proxy_values = proxies[proxy_name][b, lead_idx]
                            update_proxy_bins(
                                groups["by_proxy_bin"],
                                proxy_name,
                                proxy_values,
                                edges,
                                event_type,
                                region,
                                0,
                                base_err,
                                oracle_err,
                                true_tendency,
                                base_tendency,
                                oracle_tendency,
                            )
                            update_proxy_bins(
                                groups["by_proxy_lead_bin"],
                                proxy_name,
                                proxy_values,
                                edges,
                                event_type,
                                region,
                                lead_day,
                                base_err,
                                oracle_err,
                                true_tendency,
                                base_tendency,
                                oracle_tendency,
                            )
                            update_corr(corr_groups[(event_type, proxy_name)], proxy_values[region], reduction[region])

                        direction = direction_sector(proxies["direction_deg"][b, lead_idx])
                        direction_selected = direction[region]
                        base_selected = base_err[region]
                        oracle_selected = oracle_err[region]
                        true_selected = true_tendency[region]
                        base_tendency_selected = base_tendency[region]
                        oracle_tendency_selected = oracle_tendency[region]
                        for label in np.unique(direction_selected):
                            dir_region = direction_selected == label
                            update_acc(
                                groups["by_direction"][(event_type, str(label), lead_day)],
                                base_selected[dir_region],
                                oracle_selected[dir_region],
                                true_selected[dir_region],
                                base_tendency_selected[dir_region],
                                oracle_tendency_selected[dir_region],
                            )

                        if event_type in {"strong_abs", "strong_warming", "strong_cooling"}:
                            ys, xs = np.where(region)
                            if ys.size:
                                region_name = region_label(
                                    float(np.mean(lat_grid[ys, xs])),
                                    float(np.mean(lon_grid[ys, xs])),
                                    float(args.lat_bin_size),
                                    float(args.lon_bin_size),
                                )
                                update_acc(
                                    groups["by_region"][(event_type, region_name)],
                                    base_err[region],
                                    oracle_err[region],
                                    true_tendency[region],
                                    base_tendency[region],
                                    oracle_tendency[region],
                                )

                    if sample_strong_count > 0:
                        top_rows.append(
                            {
                                "sample_id": int(dataset_idx),
                                "init_date": str(init_date.date()),
                                "target_date": str(target_date.date()),
                                "lead_day": lead_day,
                                "month": month,
                                "season": season,
                                "strong_abs_count": sample_strong_count,
                                "strong_abs_error_reduction_sse": sample_strong_reduction,
                            }
                        )
            seen_samples += batch_size

    group_columns = {
        "by_event": ["event_type"],
        "by_lead": ["event_type", "lead_day"],
        "by_month": ["event_type", "month"],
        "by_season": ["event_type", "season"],
        "by_region": ["event_type", "region"],
        "by_event_lead": ["event_type", "lead_day"],
        "by_event_month": ["event_type", "month"],
        "by_proxy_bin": ["event_type", "proxy", "bin", "lead_day"],
        "by_proxy_lead_bin": ["event_type", "proxy", "bin", "lead_day"],
        "by_direction": ["event_type", "direction", "lead_day"],
    }
    output_files: Dict[str, str] = {}
    finalized: Dict[str, List[Dict[str, Any]]] = {}
    for group_name, accs in groups.items():
        rows = []
        for key, acc in accs.items():
            rows.append(finalize_acc(dict(zip(group_columns[group_name], key)), acc))
        rows.sort(key=lambda row: tuple(str(row.get(col, "")) for col in group_columns[group_name]))
        finalized[group_name] = rows
        path = output_dir / f"{group_name}.csv"
        write_csv(path, rows)
        output_files[group_name] = str(path)

    corr_rows = []
    for key, acc in corr_groups.items():
        event_type, proxy_name = key
        corr_rows.append(finalize_corr({"event_type": event_type, "proxy": proxy_name}, acc))
    corr_rows.sort(key=lambda row: (str(row["event_type"]), str(row["proxy"])))
    write_csv(output_dir / "proxy_correlations.csv", corr_rows)
    output_files["proxy_correlations"] = str(output_dir / "proxy_correlations.csv")

    top_rows.sort(key=lambda row: row["strong_abs_error_reduction_sse"], reverse=True)
    write_csv(output_dir / "top_strong_event_improvements.csv", top_rows[: int(args.top_k)])
    write_csv(output_dir / "top_strong_event_degradations.csv", list(reversed(top_rows[-int(args.top_k) :])))
    output_files["top_strong_event_improvements"] = str(output_dir / "top_strong_event_improvements.csv")
    output_files["top_strong_event_degradations"] = str(output_dir / "top_strong_event_degradations.csv")

    report = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "base_mask": {"name": base_name, "keep_leads": base_keep},
        "oracle_mask": {"name": oracle_name, "keep_leads": oracle_keep},
        "threshold_C": float(args.threshold),
        "outputs": output_files,
        "by_event": finalized["by_event"],
        "proxy_correlations": corr_rows,
    }
    with open(output_dir / "future_wind_mechanism.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=json_default)

    by_event = {row["event_type"]: row for row in finalized["by_event"]}
    proxy_rows = sorted(
        [
            row
            for row in finalized["by_proxy_lead_bin"]
            if row["event_type"] in {"strong_abs", "strong_cooling", "strong_warming"}
        ],
        key=lambda row: row["error_reduction_sse"],
        reverse=True,
    )
    print("\n========== FUTURE WIND MECHANISM ==========")
    print(f"compare: {base_name} -> {oracle_name}")
    for event_type in EVENT_TYPES:
        row = by_event.get(event_type)
        if not row:
            continue
        print(
            f"{event_type}: base={row['base_rmse_C']:.4f} oracle={row['oracle_rmse_C']:.4f} "
            f"rel_reduction={row['relative_sse_reduction']:.3f} improved={row['improved_fraction']:.3f} "
            f"base_amp={row['base_amp_ratio']:.3f} oracle_amp={row['oracle_amp_ratio']:.3f}"
        )
    print("top positive proxy bins:")
    for row in proxy_rows[:10]:
        print(
            f"  {row['event_type']} {row['proxy']} {row['bin']} "
            f"lead={row['lead_day']} reduction={row['error_reduction_sse']:.3e} "
            f"rel={row['relative_sse_reduction']:.3f} count={row['count']:.0f}"
        )
    print(f"output: {output_dir}")
    print("===========================================\n")


if __name__ == "__main__":
    main()

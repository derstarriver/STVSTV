from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import ChannelStats, NetCDFSequenceDataset, compute_channel_stats  # noqa: E402
from src.stv.utils import load_config  # noqa: E402


DEFAULT_PROXY_CHANNELS = ["speed", "cumulative_stress", "cumulative_stress_u", "cumulative_stress_v"]
EVENT_TYPES = ("all", "weak", "strong_abs", "strong_warming", "strong_cooling")


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return str(value.date())
    return str(value)


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_shape(text: str) -> Tuple[int, int]:
    token = text.lower().replace(" ", "")
    if "x" not in token:
        raise ValueError(f"Shape must look like HxW, got {text!r}.")
    h_s, w_s = token.split("x", 1)
    h, w = int(h_s), int(w_s)
    if h <= 0 or w <= 0:
        raise ValueError(f"Shape values must be positive, got {text!r}.")
    return h, w


def parse_csv_or_list(value: Optional[str], default: Sequence[str]) -> List[str]:
    if value is None:
        return list(default)
    text = value.strip()
    if not text:
        return []
    if text.lower() in {"none", "null", "empty", "-"}:
        return []
    return [item.strip() for item in text.replace(",", " ").split() if item.strip()]


def select_indices(n: int, max_samples: Optional[int]) -> np.ndarray:
    if max_samples is None or max_samples <= 0 or max_samples >= n:
        return np.arange(n, dtype=np.int64)
    if max_samples == 1:
        return np.asarray([0], dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, int(max_samples)).round().astype(np.int64))


def _feature_modes(x: torch.Tensor, modes: Sequence[str], recent_days: int, trend_days: int) -> List[torch.Tensor]:
    tensors: List[torch.Tensor] = []
    t = x.shape[0]
    recent_days = max(1, min(int(recent_days), t))
    trend_days = max(1, min(int(trend_days), t))
    for mode in modes:
        if mode == "last":
            tensors.append(x[-1])
        elif mode in {"recent_mean", "mean_recent"}:
            tensors.append(x[-recent_days:].mean(dim=0))
        elif mode == "mean":
            tensors.append(x.mean(dim=0))
        elif mode == "trend":
            tensors.append(x[-1] - x[-trend_days])
        elif mode in {"std", "temporal_std"}:
            tensors.append(x.std(dim=0, unbiased=False))
        else:
            raise ValueError(f"Unsupported history mode {mode!r}.")
    return tensors


def extract_history_feature(
    sample: Dict[str, torch.Tensor],
    spatial_shape: Tuple[int, int],
    modes: Sequence[str],
    recent_days: int,
    trend_days: int,
) -> np.ndarray:
    x = sample["x"].float()
    pooled_parts = []
    for part in _feature_modes(x, modes, recent_days, trend_days):
        pooled = F.adaptive_avg_pool2d(part.unsqueeze(0), spatial_shape).squeeze(0)
        pooled_parts.append(pooled.reshape(-1))
    return torch.cat(pooled_parts).cpu().numpy().astype(np.float32)


def _masked_stats(field: np.ndarray, valid: np.ndarray) -> Tuple[float, float, float]:
    vals = field[valid]
    if vals.size == 0:
        return 0.0, 0.0, 0.0
    vals = vals.astype(np.float64, copy=False)
    return float(vals.mean()), float(np.abs(vals).mean()), float(vals.std())


def extract_future_summary(
    sample: Dict[str, torch.Tensor],
    threshold: float,
    proxy_names: Sequence[str],
) -> Dict[str, np.ndarray]:
    y = sample["y"].numpy().astype(np.float32)
    last = sample["last_sst"].numpy().astype(np.float32)
    mask = sample["mask"].numpy() > 0
    tendency = y - last[None, :, :, :]

    pred_len = y.shape[0]
    proxy_count = len(proxy_names)
    tendency_mean = np.zeros(pred_len, dtype=np.float32)
    tendency_abs_mean = np.zeros(pred_len, dtype=np.float32)
    tendency_std = np.zeros(pred_len, dtype=np.float32)
    strong_abs_fraction = np.zeros(pred_len, dtype=np.float32)
    strong_warming_fraction = np.zeros(pred_len, dtype=np.float32)
    strong_cooling_fraction = np.zeros(pred_len, dtype=np.float32)
    proxy_mean = np.zeros((pred_len, proxy_count), dtype=np.float32)
    proxy_abs_mean = np.zeros((pred_len, proxy_count), dtype=np.float32)
    proxy_std = np.zeros((pred_len, proxy_count), dtype=np.float32)

    future = sample.get("future_forcing")
    future_np = future.numpy().astype(np.float32) if future is not None else None
    if future_np is not None and future_np.shape[1] < proxy_count:
        raise ValueError(
            f"future_forcing has {future_np.shape[1]} channels, but {proxy_count} proxy names were requested."
        )

    for lead_idx in range(pred_len):
        valid = mask[lead_idx, 0]
        vals = tendency[lead_idx, 0]
        mean, abs_mean, std = _masked_stats(vals, valid)
        tendency_mean[lead_idx] = mean
        tendency_abs_mean[lead_idx] = abs_mean
        tendency_std[lead_idx] = std
        denom = max(float(valid.sum()), 1.0)
        strong_abs_fraction[lead_idx] = float((np.abs(vals[valid]) >= threshold).sum()) / denom
        strong_warming_fraction[lead_idx] = float((vals[valid] >= threshold).sum()) / denom
        strong_cooling_fraction[lead_idx] = float((vals[valid] <= -threshold).sum()) / denom
        if future_np is not None:
            for ch in range(proxy_count):
                p_mean, p_abs_mean, p_std = _masked_stats(future_np[lead_idx, ch], valid)
                proxy_mean[lead_idx, ch] = p_mean
                proxy_abs_mean[lead_idx, ch] = p_abs_mean
                proxy_std[lead_idx, ch] = p_std

    return {
        "tendency_mean": tendency_mean,
        "tendency_abs_mean": tendency_abs_mean,
        "tendency_std": tendency_std,
        "strong_abs_fraction": strong_abs_fraction,
        "strong_warming_fraction": strong_warming_fraction,
        "strong_cooling_fraction": strong_cooling_fraction,
        "proxy_mean": proxy_mean,
        "proxy_abs_mean": proxy_abs_mean,
        "proxy_std": proxy_std,
    }


def dominant_label(warming_fraction: float, cooling_fraction: float, strong_abs_fraction: float, event_area_fraction: float) -> str:
    if strong_abs_fraction < event_area_fraction:
        return "weak"
    if warming_fraction >= cooling_fraction:
        return "strong_warming"
    return "strong_cooling"


def label_to_int(label: str) -> int:
    return {"weak": 0, "strong_warming": 1, "strong_cooling": 2}[label]


def collect_dataset(
    dataset: NetCDFSequenceDataset,
    split: str,
    sample_indices: np.ndarray,
    spatial_shape: Tuple[int, int],
    modes: Sequence[str],
    recent_days: int,
    trend_days: int,
    threshold: float,
    event_area_fraction: float,
    proxy_names: Sequence[str],
) -> Dict[str, Any]:
    features: List[np.ndarray] = []
    tendency_mean: List[np.ndarray] = []
    tendency_abs_mean: List[np.ndarray] = []
    tendency_std: List[np.ndarray] = []
    strong_abs_fraction: List[np.ndarray] = []
    strong_warming_fraction: List[np.ndarray] = []
    strong_cooling_fraction: List[np.ndarray] = []
    proxy_mean: List[np.ndarray] = []
    proxy_abs_mean: List[np.ndarray] = []
    proxy_std: List[np.ndarray] = []
    rows: List[Dict[str, Any]] = []
    labels: List[str] = []
    sample_start_indices: List[int] = []

    for local_idx in tqdm(sample_indices.tolist(), desc=f"collect {split} descriptors"):
        sample = dataset[int(local_idx)]
        features.append(extract_history_feature(sample, spatial_shape, modes, recent_days, trend_days))
        future = extract_future_summary(sample, threshold, proxy_names)
        tendency_mean.append(future["tendency_mean"])
        tendency_abs_mean.append(future["tendency_abs_mean"])
        tendency_std.append(future["tendency_std"])
        strong_abs_fraction.append(future["strong_abs_fraction"])
        strong_warming_fraction.append(future["strong_warming_fraction"])
        strong_cooling_fraction.append(future["strong_cooling_fraction"])
        proxy_mean.append(future["proxy_mean"])
        proxy_abs_mean.append(future["proxy_abs_mean"])
        proxy_std.append(future["proxy_std"])

        start = int(dataset.indices[int(local_idx)])
        base_date = pd.Timestamp(dataset.times[start + dataset.input_len - 1])
        target_start = pd.Timestamp(dataset.times[start + dataset.input_len])
        target_end = pd.Timestamp(dataset.times[start + dataset.input_len + dataset.pred_len - 1])
        strong_abs_total = float(future["strong_abs_fraction"].mean())
        warming_total = float(future["strong_warming_fraction"].mean())
        cooling_total = float(future["strong_cooling_fraction"].mean())
        label = dominant_label(warming_total, cooling_total, strong_abs_total, event_area_fraction)
        labels.append(label)
        sample_start_indices.append(start)
        rows.append(
            {
                "split": split,
                "dataset_idx": int(local_idx),
                "source_time_index": start,
                "base_date": str(base_date.date()),
                "target_start": str(target_start.date()),
                "target_end": str(target_end.date()),
                "month": int(target_start.month),
                "dominant_event": label,
                "strong_abs_fraction": strong_abs_total,
                "strong_warming_fraction": warming_total,
                "strong_cooling_fraction": cooling_total,
                "tendency_abs_mean_C": float(future["tendency_abs_mean"].mean()),
                "tendency_mean_C": float(future["tendency_mean"].mean()),
            }
        )

    return {
        "features": np.stack(features).astype(np.float32),
        "tendency_mean": np.stack(tendency_mean).astype(np.float32),
        "tendency_abs_mean": np.stack(tendency_abs_mean).astype(np.float32),
        "tendency_std": np.stack(tendency_std).astype(np.float32),
        "strong_abs_fraction": np.stack(strong_abs_fraction).astype(np.float32),
        "strong_warming_fraction": np.stack(strong_warming_fraction).astype(np.float32),
        "strong_cooling_fraction": np.stack(strong_cooling_fraction).astype(np.float32),
        "proxy_mean": np.stack(proxy_mean).astype(np.float32),
        "proxy_abs_mean": np.stack(proxy_abs_mean).astype(np.float32),
        "proxy_std": np.stack(proxy_std).astype(np.float32),
        "rows": rows,
        "labels": np.asarray(labels, dtype=object),
        "label_ids": np.asarray([label_to_int(label) for label in labels], dtype=np.int64),
        "sample_start_indices": np.asarray(sample_start_indices, dtype=np.int64),
    }


def standardize_features(reference: np.ndarray, query: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    mean = reference.mean(axis=0, keepdims=True)
    std = reference.std(axis=0, keepdims=True)
    keep = std.reshape(-1) > eps
    ref_z = (reference[:, keep] - mean[:, keep]) / std[:, keep]
    qry_z = (query[:, keep] - mean[:, keep]) / std[:, keep]
    return ref_z.astype(np.float32), qry_z.astype(np.float32), {
        "raw_feature_dim": int(reference.shape[1]),
        "kept_feature_dim": int(ref_z.shape[1]),
        "dropped_constant_dims": int(reference.shape[1] - ref_z.shape[1]),
    }


def apply_random_projection(
    reference: np.ndarray,
    query: np.ndarray,
    projection_dim: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if projection_dim <= 0 or projection_dim >= reference.shape[1]:
        return reference, query, {"enabled": False, "dim": int(reference.shape[1])}
    rng = np.random.default_rng(int(seed))
    proj = rng.normal(0.0, 1.0 / math.sqrt(float(projection_dim)), size=(reference.shape[1], projection_dim))
    ref_p = reference @ proj.astype(np.float32)
    qry_p = query @ proj.astype(np.float32)
    return ref_p.astype(np.float32), qry_p.astype(np.float32), {
        "enabled": True,
        "dim": int(projection_dim),
        "seed": int(seed),
    }


def nearest_neighbors(
    reference: np.ndarray,
    query: np.ndarray,
    k: int,
    chunk_size: int,
    reference_start_indices: np.ndarray,
    query_start_indices: np.ndarray,
    exclude_radius_days: int,
) -> Tuple[np.ndarray, np.ndarray]:
    k = min(int(k), reference.shape[0])
    if k <= 0:
        raise ValueError("k must be positive.")
    ref_norm = np.sum(np.square(reference), axis=1)[None, :]
    qry_norm = np.sum(np.square(query), axis=1)[:, None]
    all_indices = np.zeros((query.shape[0], k), dtype=np.int64)
    all_distances = np.zeros((query.shape[0], k), dtype=np.float32)
    chunk_size = max(1, int(chunk_size))
    for start in tqdm(range(0, query.shape[0], chunk_size), desc="nearest-neighbor search"):
        end = min(start + chunk_size, query.shape[0])
        dist = qry_norm[start:end] + ref_norm - 2.0 * (query[start:end] @ reference.T)
        np.maximum(dist, 0.0, out=dist)
        if exclude_radius_days >= 0:
            day_delta = np.abs(query_start_indices[start:end, None] - reference_start_indices[None, :])
            dist = np.where(day_delta <= exclude_radius_days, np.inf, dist)
        kth = min(k - 1, dist.shape[1] - 1)
        idx = np.argpartition(dist, kth=kth, axis=1)[:, :k]
        vals = np.take_along_axis(dist, idx, axis=1)
        order = np.argsort(vals, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        vals = np.take_along_axis(vals, order, axis=1)
        all_indices[start:end] = idx
        all_distances[start:end] = vals.astype(np.float32)
    return all_indices, all_distances


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(diff)))) if diff.size else 0.0


def entropy_from_rates(rates: Sequence[float]) -> float:
    probs = np.asarray(rates, dtype=np.float64)
    probs = probs[probs > 0]
    if probs.size == 0:
        return 0.0
    return float(-(probs * np.log(probs)).sum() / math.log(3.0))


def query_event_groups(query_row: Dict[str, Any], event_area_fraction: float) -> List[str]:
    groups = ["all"]
    if query_row["dominant_event"] == "weak":
        groups.append("weak")
    if query_row["strong_abs_fraction"] >= event_area_fraction:
        groups.append("strong_abs")
    if query_row["strong_warming_fraction"] >= event_area_fraction:
        groups.append("strong_warming")
    if query_row["strong_cooling_fraction"] >= event_area_fraction:
        groups.append("strong_cooling")
    return groups


def summarize_query_branching(
    reference: Dict[str, Any],
    query: Dict[str, Any],
    nn_idx: np.ndarray,
    nn_dist: np.ndarray,
    proxy_names: Sequence[str],
    event_area_fraction: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Dict[str, float]]]:
    query_rows: List[Dict[str, Any]] = []
    lead_rows: List[Dict[str, Any]] = []
    proxy_rows: List[Dict[str, Any]] = []

    group_acc: Dict[str, Dict[str, float]] = {
        name: {
            "count": 0.0,
            "nn_distance_mean": 0.0,
            "future_tendency_dispersion_C": 0.0,
            "future_abs_tendency_dispersion_C": 0.0,
            "future_proxy_dispersion": 0.0,
            "query_tendency_to_neighbor_mean_rmse_C": 0.0,
            "query_proxy_to_neighbor_mean_rmse": 0.0,
            "neighbor_same_event_rate": 0.0,
            "neighbor_opposite_strong_rate": 0.0,
            "neighbor_event_entropy": 0.0,
            "neighbor_strong_abs_rate": 0.0,
            "neighbor_strong_warming_rate": 0.0,
            "neighbor_strong_cooling_rate": 0.0,
        }
        for name in EVENT_TYPES
    }

    lead_acc: Dict[Tuple[str, int], Dict[str, float]] = {}
    proxy_acc: Dict[Tuple[str, str], Dict[str, float]] = {}

    for qi, base_row in enumerate(query["rows"]):
        nbr = nn_idx[qi]
        labels = reference["labels"][nbr]
        weak_rate = float(np.mean(labels == "weak"))
        warm_rate = float(np.mean(labels == "strong_warming"))
        cool_rate = float(np.mean(labels == "strong_cooling"))
        strong_abs_rate = warm_rate + cool_rate
        same_rate = float(np.mean(labels == base_row["dominant_event"]))
        if base_row["dominant_event"] == "strong_warming":
            opposite_rate = cool_rate
        elif base_row["dominant_event"] == "strong_cooling":
            opposite_rate = warm_rate
        else:
            opposite_rate = strong_abs_rate

        nbr_tendency = reference["tendency_mean"][nbr]
        nbr_abs_tendency = reference["tendency_abs_mean"][nbr]
        nbr_proxy = reference["proxy_mean"][nbr]
        query_tendency = query["tendency_mean"][qi]
        query_proxy = query["proxy_mean"][qi]

        future_tendency_disp = float(nbr_tendency.std(axis=0).mean())
        future_abs_tendency_disp = float(nbr_abs_tendency.std(axis=0).mean())
        future_proxy_disp = float(nbr_proxy.std(axis=0).mean()) if nbr_proxy.shape[-1] else 0.0
        query_tendency_rmse = rmse(query_tendency, nbr_tendency.mean(axis=0))
        query_proxy_rmse = rmse(query_proxy, nbr_proxy.mean(axis=0)) if nbr_proxy.shape[-1] else 0.0
        event_entropy = entropy_from_rates([weak_rate, warm_rate, cool_rate])

        row = {
            **base_row,
            "k": int(len(nbr)),
            "nn_distance_mean": float(np.mean(nn_dist[qi])),
            "nn_distance_min": float(np.min(nn_dist[qi])),
            "neighbor_dates": "|".join(reference["rows"][int(ri)]["target_start"] for ri in nbr[: min(5, len(nbr))]),
            "neighbor_same_event_rate": same_rate,
            "neighbor_opposite_strong_rate": opposite_rate,
            "neighbor_event_entropy": event_entropy,
            "neighbor_strong_abs_rate": strong_abs_rate,
            "neighbor_strong_warming_rate": warm_rate,
            "neighbor_strong_cooling_rate": cool_rate,
            "future_tendency_dispersion_C": future_tendency_disp,
            "future_abs_tendency_dispersion_C": future_abs_tendency_disp,
            "future_proxy_dispersion": future_proxy_disp,
            "query_tendency_to_neighbor_mean_rmse_C": query_tendency_rmse,
            "query_proxy_to_neighbor_mean_rmse": query_proxy_rmse,
        }
        query_rows.append(row)

        groups = query_event_groups(base_row, event_area_fraction)
        for group in groups:
            acc = group_acc[group]
            acc["count"] += 1.0
            for key in (
                "nn_distance_mean",
                "future_tendency_dispersion_C",
                "future_abs_tendency_dispersion_C",
                "future_proxy_dispersion",
                "query_tendency_to_neighbor_mean_rmse_C",
                "query_proxy_to_neighbor_mean_rmse",
                "neighbor_same_event_rate",
                "neighbor_opposite_strong_rate",
                "neighbor_event_entropy",
                "neighbor_strong_abs_rate",
                "neighbor_strong_warming_rate",
                "neighbor_strong_cooling_rate",
            ):
                acc[key] += float(row[key])

        for lead_idx in range(query["tendency_mean"].shape[1]):
            lead = lead_idx + 1
            nbr_t = nbr_tendency[:, lead_idx]
            nbr_abs = nbr_abs_tendency[:, lead_idx]
            nbr_warm_frac = reference["strong_warming_fraction"][nbr, lead_idx]
            nbr_cool_frac = reference["strong_cooling_fraction"][nbr, lead_idx]
            nbr_abs_frac = reference["strong_abs_fraction"][nbr, lead_idx]
            for group in groups:
                key = (group, lead)
                if key not in lead_acc:
                    lead_acc[key] = {
                        "count": 0.0,
                        "neighbor_tendency_mean_std_C": 0.0,
                        "neighbor_abs_tendency_mean_std_C": 0.0,
                        "query_tendency_mean_abs_error_C": 0.0,
                        "neighbor_strong_abs_fraction_mean": 0.0,
                        "neighbor_strong_warming_fraction_mean": 0.0,
                        "neighbor_strong_cooling_fraction_mean": 0.0,
                        "neighbor_strong_abs_fraction_std": 0.0,
                        "neighbor_strong_warming_fraction_std": 0.0,
                        "neighbor_strong_cooling_fraction_std": 0.0,
                    }
                acc = lead_acc[key]
                acc["count"] += 1.0
                acc["neighbor_tendency_mean_std_C"] += float(nbr_t.std())
                acc["neighbor_abs_tendency_mean_std_C"] += float(nbr_abs.std())
                acc["query_tendency_mean_abs_error_C"] += float(abs(query_tendency[lead_idx] - nbr_t.mean()))
                acc["neighbor_strong_abs_fraction_mean"] += float(nbr_abs_frac.mean())
                acc["neighbor_strong_warming_fraction_mean"] += float(nbr_warm_frac.mean())
                acc["neighbor_strong_cooling_fraction_mean"] += float(nbr_cool_frac.mean())
                acc["neighbor_strong_abs_fraction_std"] += float(nbr_abs_frac.std())
                acc["neighbor_strong_warming_fraction_std"] += float(nbr_warm_frac.std())
                acc["neighbor_strong_cooling_fraction_std"] += float(nbr_cool_frac.std())

        for proxy_idx, proxy_name in enumerate(proxy_names):
            nbr_p = nbr_proxy[:, :, proxy_idx] if len(proxy_names) else np.zeros((len(nbr), 0), dtype=np.float32)
            qry_p = query_proxy[:, proxy_idx] if len(proxy_names) else np.zeros((0,), dtype=np.float32)
            for group in groups:
                key = (group, proxy_name)
                if key not in proxy_acc:
                    proxy_acc[key] = {
                        "count": 0.0,
                        "neighbor_proxy_mean_std": 0.0,
                        "query_proxy_to_neighbor_mean_rmse": 0.0,
                        "neighbor_proxy_abs_mean": 0.0,
                    }
                acc = proxy_acc[key]
                acc["count"] += 1.0
                acc["neighbor_proxy_mean_std"] += float(nbr_p.std(axis=0).mean())
                acc["query_proxy_to_neighbor_mean_rmse"] += rmse(qry_p, nbr_p.mean(axis=0))
                acc["neighbor_proxy_abs_mean"] += float(np.abs(nbr_p).mean())

    for group, acc in group_acc.items():
        count = max(acc["count"], 1.0)
        for key in list(acc.keys()):
            if key != "count":
                acc[key] /= count

    for (group, lead), acc in sorted(lead_acc.items()):
        count = max(acc["count"], 1.0)
        row = {"event_type": group, "lead_day": lead, "query_count": int(acc["count"])}
        row.update({key: value / count for key, value in acc.items() if key != "count"})
        lead_rows.append(row)

    for (group, proxy_name), acc in sorted(proxy_acc.items()):
        count = max(acc["count"], 1.0)
        row = {"event_type": group, "proxy": proxy_name, "query_count": int(acc["count"])}
        row.update({key: value / count for key, value in acc.items() if key != "count"})
        proxy_rows.append(row)

    return query_rows, lead_rows, proxy_rows, group_acc


def make_summary_rows(group_acc: Dict[str, Dict[str, float]]) -> List[Dict[str, Any]]:
    rows = []
    for event_type in EVENT_TYPES:
        acc = group_acc[event_type]
        if acc["count"] <= 0:
            continue
        row = {"event_type": event_type, "query_count": int(acc["count"])}
        row.update({key: value for key, value in acc.items() if key != "count"})
        rows.append(row)
    return rows


def prepare_data_cfg(
    cfg: Dict[str, Any],
    future_proxy_channels: Sequence[str],
    future_forcing_channels: Sequence[str],
    preload: Optional[bool],
) -> Dict[str, Any]:
    data_cfg = dict(cfg["data"])
    data_cfg["return_future_wind_proxy_channels"] = list(future_proxy_channels)
    data_cfg["return_future_forcing_channels"] = list(future_forcing_channels)
    if preload is not None:
        data_cfg["preload"] = bool(preload)
    return data_cfg


def load_or_compute_stats(
    data_cfg: Dict[str, Any],
    reference_split: str,
    history_channels: Sequence[str],
    max_samples: Optional[int],
) -> ChannelStats:
    base = NetCDFSequenceDataset(data_cfg, reference_split, history_channels)
    return compute_channel_stats(base, max_samples=max_samples)


def build_interpretation(summary_rows: List[Dict[str, Any]]) -> List[str]:
    by_type = {row["event_type"]: row for row in summary_rows}
    notes: List[str] = []
    strong = by_type.get("strong_abs")
    if strong:
        same = float(strong.get("neighbor_same_event_rate", 0.0))
        entropy = float(strong.get("neighbor_event_entropy", 0.0))
        tend_err = float(strong.get("query_tendency_to_neighbor_mean_rmse_C", 0.0))
        if same < 0.55 or entropy > 0.65:
            notes.append(
                "Strong-event nearest neighbors have mixed future labels; this supports a history-similar/future-branching interpretation."
            )
        elif same > 0.70 and entropy < 0.45:
            notes.append(
                "Strong-event nearest neighbors mostly share future labels; this weakens the information-branching explanation and points to model-utilization limits."
            )
        else:
            notes.append(
                "Strong-event nearest-neighbor labels are partly mixed; ambiguity exists, but it is not decisive without comparing against model error."
            )
        if tend_err > 0.05:
            notes.append(
                f"Neighbor-mean future tendency differs from the query by about {tend_err:.3f} C at descriptor level, so similar histories do not fully pin down future tendency."
            )
    cooling = by_type.get("strong_cooling")
    if cooling:
        same = float(cooling.get("neighbor_same_event_rate", 0.0))
        opposite = float(cooling.get("neighbor_opposite_strong_rate", 0.0))
        notes.append(
            f"For strong-cooling queries, nearest-neighbor same-event rate is {same:.3f} and opposite strong-event rate is {opposite:.3f}."
        )
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose whether similar historical SST/wind windows branch into different future wind proxy "
            "and SST tendency outcomes."
        )
    )
    parser.add_argument("--config", required=True, help="Existing STV YAML config.")
    parser.add_argument("--output", required=True, help="Output directory.")
    parser.add_argument("--reference-split", default="train", help="Split used as nearest-neighbor reference library.")
    parser.add_argument("--query-split", default="test", help="Split whose samples are queried.")
    parser.add_argument(
        "--history-channels",
        default=None,
        help="Comma/space separated historical channels. Default: sst,u10,v10 when wind_path exists, else sst.",
    )
    parser.add_argument(
        "--future-proxy-channels",
        default=",".join(DEFAULT_PROXY_CHANNELS),
        help="Comma/space separated future wind proxy channels; use none to disable.",
    )
    parser.add_argument(
        "--future-forcing-channels",
        default="",
        help="Optional raw future forcing channels, e.g. u10,v10. Usually leave empty when using proxy channels.",
    )
    parser.add_argument("--history-spatial-shape", default="8x12", help="Adaptive pooling size for history features.")
    parser.add_argument("--history-modes", default="last,recent_mean,trend,std", help="History summary modes.")
    parser.add_argument("--recent-days", type=int, default=7)
    parser.add_argument("--trend-days", type=int, default=14)
    parser.add_argument("--k", type=int, default=20, help="Number of nearest neighbors.")
    parser.add_argument("--distance-chunk-size", type=int, default=128)
    parser.add_argument("--projection-dim", type=int, default=512, help="Random projection dim; <=0 disables projection.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5, help="Strong tendency threshold in C.")
    parser.add_argument(
        "--event-area-fraction",
        type=float,
        default=0.05,
        help="Sample is treated as strong when mean strong-pixel fraction across leads exceeds this value.",
    )
    parser.add_argument("--max-reference-samples", type=int, default=None)
    parser.add_argument("--max-query-samples", type=int, default=None)
    parser.add_argument("--stats-max-samples", type=int, default=None)
    parser.add_argument(
        "--exclude-same-split-days",
        type=int,
        default=45,
        help="If reference/query split are the same, exclude neighbors within this many source days. Use -1 to disable.",
    )
    preload_group = parser.add_mutually_exclusive_group()
    preload_group.add_argument("--preload", action="store_true", help="Force dataset preload on.")
    preload_group.add_argument("--no-preload", action="store_true", help="Force dataset preload off.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    default_history = ["sst", "u10", "v10"] if cfg.get("data", {}).get("wind_path") else ["sst"]
    history_channels = parse_csv_or_list(args.history_channels, default_history)
    future_proxy_channels = parse_csv_or_list(args.future_proxy_channels, DEFAULT_PROXY_CHANNELS)
    future_forcing_channels = parse_csv_or_list(args.future_forcing_channels, [])
    proxy_names = list(future_forcing_channels) + list(future_proxy_channels)
    modes = parse_csv_or_list(args.history_modes, ["last", "recent_mean", "trend", "std"])
    spatial_shape = parse_shape(args.history_spatial_shape)
    preload: Optional[bool] = True if args.preload else False if args.no_preload else None

    if not history_channels:
        raise ValueError("At least one history channel is required.")
    if {"u10", "v10"} & set(history_channels + future_forcing_channels + future_proxy_channels):
        if not cfg.get("data", {}).get("wind_path"):
            raise ValueError("Wind-derived channels were requested but data.wind_path is not set.")

    data_cfg = prepare_data_cfg(cfg, future_proxy_channels, future_forcing_channels, preload)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats_max = args.stats_max_samples
    if stats_max is None:
        stats_max = cfg.get("data", {}).get("stats_max_samples")
    print("Computing history channel stats...")
    stats = load_or_compute_stats(data_cfg, args.reference_split, history_channels, stats_max)
    reference_ds = NetCDFSequenceDataset(data_cfg, args.reference_split, history_channels, stats=stats)
    query_ds = NetCDFSequenceDataset(data_cfg, args.query_split, history_channels, stats=stats)
    ref_indices = select_indices(len(reference_ds), args.max_reference_samples)
    query_indices = select_indices(len(query_ds), args.max_query_samples)

    print(
        "Collecting descriptors: "
        f"reference={args.reference_split}({len(ref_indices)}/{len(reference_ds)}), "
        f"query={args.query_split}({len(query_indices)}/{len(query_ds)}), "
        f"history_channels={history_channels}, future={proxy_names}"
    )
    reference = collect_dataset(
        reference_ds,
        args.reference_split,
        ref_indices,
        spatial_shape,
        modes,
        args.recent_days,
        args.trend_days,
        args.threshold,
        args.event_area_fraction,
        proxy_names,
    )
    query = collect_dataset(
        query_ds,
        args.query_split,
        query_indices,
        spatial_shape,
        modes,
        args.recent_days,
        args.trend_days,
        args.threshold,
        args.event_area_fraction,
        proxy_names,
    )

    ref_feat, qry_feat, feature_report = standardize_features(reference["features"], query["features"])
    ref_feat, qry_feat, projection_report = apply_random_projection(ref_feat, qry_feat, args.projection_dim, args.seed)
    exclude_days = int(args.exclude_same_split_days) if args.reference_split == args.query_split else -1
    nn_idx, nn_dist = nearest_neighbors(
        ref_feat,
        qry_feat,
        args.k,
        args.distance_chunk_size,
        reference["sample_start_indices"],
        query["sample_start_indices"],
        exclude_days,
    )

    query_rows, lead_rows, proxy_rows, group_acc = summarize_query_branching(
        reference,
        query,
        nn_idx,
        nn_dist,
        proxy_names,
        args.event_area_fraction,
    )
    summary_rows = make_summary_rows(group_acc)
    interpretation = build_interpretation(summary_rows)

    write_csv(out_dir / "query_branching_summary.csv", query_rows)
    write_csv(out_dir / "summary_by_event.csv", summary_rows)
    write_csv(out_dir / "summary_by_event_lead.csv", lead_rows)
    write_csv(out_dir / "summary_by_event_proxy.csv", proxy_rows)

    most_ambiguous = sorted(query_rows, key=lambda row: row["neighbor_event_entropy"], reverse=True)[:30]
    lowest_same = sorted(query_rows, key=lambda row: row["neighbor_same_event_rate"])[:30]
    write_csv(out_dir / "top_ambiguous_queries.csv", most_ambiguous)
    write_csv(out_dir / "lowest_same_event_queries.csv", lowest_same)

    report = {
        "config": args.config,
        "reference_split": args.reference_split,
        "query_split": args.query_split,
        "history_channels": history_channels,
        "history_modes": modes,
        "history_spatial_shape": list(spatial_shape),
        "future_forcing_channels": future_forcing_channels,
        "future_proxy_channels": future_proxy_channels,
        "proxy_names": proxy_names,
        "threshold_C": args.threshold,
        "event_area_fraction": args.event_area_fraction,
        "k": args.k,
        "reference_samples": int(len(ref_indices)),
        "query_samples": int(len(query_indices)),
        "feature_report": feature_report,
        "projection_report": projection_report,
        "exclude_same_split_days": exclude_days,
        "summary_by_event": summary_rows,
        "interpretation": interpretation,
    }
    with open(out_dir / "history_future_branching_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=json_default)

    print("\n========== HISTORY-FUTURE BRANCHING DIAGNOSIS ==========")
    print(f"reference: {args.reference_split} samples={len(ref_indices)}")
    print(f"query: {args.query_split} samples={len(query_indices)}")
    print(f"history channels: {history_channels}")
    print(f"future descriptors: {proxy_names if proxy_names else '[none]'}")
    for row in summary_rows:
        print(
            f"{row['event_type']}: n={row['query_count']} "
            f"same_event={row['neighbor_same_event_rate']:.3f} "
            f"opp_event={row['neighbor_opposite_strong_rate']:.3f} "
            f"entropy={row['neighbor_event_entropy']:.3f} "
            f"tendency_disp={row['future_tendency_dispersion_C']:.4f}C "
            f"query_vs_nn_tendency={row['query_tendency_to_neighbor_mean_rmse_C']:.4f}C"
        )
    if interpretation:
        print("notes:")
        for note in interpretation:
            print(f"  - {note}")
    print(f"output: {out_dir}")
    print("========================================================")


if __name__ == "__main__":
    main()

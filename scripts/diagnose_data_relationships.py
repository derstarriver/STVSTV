import argparse
import csv
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import (  # noqa: E402
    _day_of_year_365,
    _first_existing_var,
    _lat_coord,
    _load_daily_climatology,
    _load_static_mask,
    _lon_coord,
    _time_coord,
)
from src.stv.utils import ensure_dir, load_config  # noqa: E402


_PLOT_WARNING_PRINTED = False


def get_pyplot():
    global _PLOT_WARNING_PRINTED
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ModuleNotFoundError:
        if not _PLOT_WARNING_PRINTED:
            print("Warning: matplotlib is not installed; CSV/JSON will be saved, but PNG figures will be skipped.")
            _PLOT_WARNING_PRINTED = True
        return None


DEFAULT_PROXIES = [
    "u10",
    "v10",
    "wind_speed",
    "wind_curl",
    "wind_div",
    "sla",
    "sla_grad",
    "u_geo",
    "v_geo",
    "adv_proxy",
]

REGION_NAMES = [
    "all",
    "weak_abs_lt_0.2C",
    "medium_abs_0.2_0.5C",
    "strong_abs_ge_0.5C",
    "strong_warming_ge_0.5C",
    "strong_cooling_le_-0.5C",
    "front_top20_ssta_grad",
    "coastal_proxy",
    "open_ocean_proxy",
]

SEASONS = {
    "DJF": {12, 1, 2},
    "MAM": {3, 4, 5},
    "JJA": {6, 7, 8},
    "SON": {9, 10, 11},
}


def parse_int_list(text: str) -> List[int]:
    values = []
    for item in text.split(","):
        item = item.strip()
        if item:
            values.append(int(item))
    if not values:
        raise ValueError("Integer list cannot be empty.")
    return values


def parse_str_list(text: str) -> List[str]:
    values = []
    for item in text.split(","):
        item = item.strip()
        if item:
            values.append(item)
    if not values:
        raise ValueError("String list cannot be empty.")
    return values


def write_csv(path: Path, rows: Iterable[Dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_map(
    path: Path,
    data: np.ndarray,
    title: str,
    cmap: str = "coolwarm",
    center_zero: bool = True,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> None:
    plt = get_pyplot()
    if plt is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    masked = np.ma.masked_invalid(data)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    kwargs = {}
    if vmin is not None or vmax is not None:
        kwargs.update(vmin=vmin, vmax=vmax)
    elif center_zero:
        limit = float(np.nanmax(np.abs(data))) if np.isfinite(data).any() else 1.0
        limit = max(limit, 1e-6)
        kwargs.update(vmin=-limit, vmax=limit)
    im = ax.imshow(masked, origin="lower", cmap=cmap, **kwargs)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_heatmap(
    path: Path,
    rows: Sequence[Dict],
    proxies: Sequence[str],
    leads: Sequence[int],
    lags: Sequence[int],
    value_key: str,
    title_prefix: str,
) -> None:
    plt = get_pyplot()
    if plt is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(leads), figsize=(4.2 * len(leads), 0.45 * len(proxies) + 2.2), dpi=150)
    if len(leads) == 1:
        axes = [axes]
    row_lookup = {(row["proxy"], int(row["lead_day"]), int(row["lag_days"])): row for row in rows}
    for ax, lead in zip(axes, leads):
        matrix = np.full((len(proxies), len(lags)), np.nan, dtype=np.float64)
        for i, proxy in enumerate(proxies):
            for j, lag in enumerate(lags):
                row = row_lookup.get((proxy, int(lead), int(lag)))
                if row is not None:
                    matrix[i, j] = row.get(value_key, np.nan)
        im = ax.imshow(matrix, cmap="coolwarm", vmin=-0.5, vmax=0.5, aspect="auto")
        ax.set_title(f"{title_prefix} day {lead}")
        ax.set_xticks(range(len(lags)))
        ax.set_xticklabels(lags)
        ax.set_yticks(range(len(proxies)))
        ax.set_yticklabels(proxies)
        ax.set_xlabel("Lag days")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_state_heatmap(
    path: Path,
    rows: Sequence[Dict],
    proxies: Sequence[str],
    lags: Sequence[int],
    value_key: str,
    title: str,
) -> None:
    plt = get_pyplot()
    if plt is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.full((len(proxies), len(lags)), np.nan, dtype=np.float64)
    row_lookup = {(row["proxy"], int(row["lag_days"])): row for row in rows}
    for i, proxy in enumerate(proxies):
        for j, lag in enumerate(lags):
            row = row_lookup.get((proxy, int(lag)))
            if row is not None:
                matrix[i, j] = row.get(value_key, np.nan)
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(proxies) + 2.2), dpi=150)
    im = ax.imshow(matrix, cmap="coolwarm", vmin=-0.5, vmax=0.5, aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(len(lags)))
    ax.set_xticklabels(lags)
    ax.set_yticks(range(len(proxies)))
    ax.set_yticklabels(proxies)
    ax.set_xlabel("Lag days")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def season_name(time: pd.Timestamp) -> str:
    month = int(pd.Timestamp(time).month)
    for name, months in SEASONS.items():
        if month in months:
            return name
    raise RuntimeError(f"Cannot determine season for month={month}")


def load_var_from_dataset(
    ds: xr.Dataset,
    candidates: Sequence[str],
) -> Tuple[np.ndarray, pd.DatetimeIndex, np.ndarray, np.ndarray, str]:
    var = _first_existing_var(ds, candidates)
    time_name = _time_coord(ds)
    lat_name = _lat_coord(ds)
    lon_name = _lon_coord(ds)
    if lat_name is None or lon_name is None:
        raise KeyError("Dataset must provide latitude/longitude coordinates.")

    arr = ds[var].values.astype(np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Variable {var} must be 3D (time, lat, lon), got shape={arr.shape}")

    lat = ds[lat_name].values.astype(np.float32)
    lon = ds[lon_name].values.astype(np.float32)
    if len(lat) > 1 and lat[0] > lat[-1]:
        arr = arr[:, ::-1, :]
        lat = lat[::-1]
    times = pd.to_datetime(ds[time_name].values).normalize()
    return arr, pd.DatetimeIndex(times), lat, lon, var


def align_to_common_time(
    arrays: Sequence[np.ndarray],
    times: Sequence[pd.DatetimeIndex],
) -> Tuple[List[np.ndarray], pd.DatetimeIndex]:
    common = times[0]
    for item in times[1:]:
        common = common.intersection(item)
    common = common.sort_values()
    if common.empty:
        raise ValueError("SST/Wind/SLA do not have any common timestamps.")

    aligned = []
    for arr, time_index in zip(arrays, times):
        positions = pd.Series(np.arange(len(time_index), dtype=np.int64), index=time_index)
        take = positions.loc[common].to_numpy(dtype=np.int64)
        aligned.append(arr[take])
    return aligned, common


def maybe_convert_kelvin_to_celsius(sst: np.ndarray) -> Tuple[np.ndarray, bool]:
    finite = sst[np.isfinite(sst)]
    if finite.size == 0:
        return sst, False
    median = float(np.nanmedian(finite))
    if median > 100.0:
        return sst - np.float32(273.15), True
    return sst, False


def apply_sst_anomaly(
    sst: np.ndarray,
    times: pd.DatetimeIndex,
    data_cfg: Dict,
    target_mode: str,
) -> Tuple[np.ndarray, str]:
    use_anomaly = target_mode == "anomaly" or (target_mode == "auto" and bool(data_cfg.get("use_sst_anomaly", False)))
    if not use_anomaly:
        return sst, "raw_sst"
    if not data_cfg.get("climatology_path"):
        raise ValueError("Anomaly mode requires data.climatology_path. Please run scripts/build_sst_climatology.py first.")
    climatology = _load_daily_climatology(data_cfg["climatology_path"], data_cfg.get("climatology_var", "sst_climatology"))
    if climatology.shape[-2:] != sst.shape[-2:]:
        raise ValueError(f"Climatology shape {climatology.shape[-2:]} does not match SST shape {sst.shape[-2:]}")
    doys = np.asarray([_day_of_year_365(t) - 1 for t in times], dtype=np.int64)
    return sst - climatology[doys], "ssta"


def make_coastal_mask(ocean_mask: np.ndarray, radius: int = 1) -> np.ndarray:
    ocean = ocean_mask.astype(bool)
    if radius < 1:
        return np.zeros_like(ocean, dtype=bool)
    padded = np.pad(ocean, radius, mode="constant", constant_values=False)
    interior = np.ones_like(ocean, dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            view = padded[radius + dy : radius + dy + ocean.shape[0], radius + dx : radius + dx + ocean.shape[1]]
            interior &= view
    return ocean & ~interior


def grad_xy(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dx = np.full_like(arr, np.nan, dtype=np.float32)
    dy = np.full_like(arr, np.nan, dtype=np.float32)
    dx[:, 1:-1] = (arr[:, 2:] - arr[:, :-2]) * np.float32(0.5)
    dx[:, 0] = arr[:, 1] - arr[:, 0]
    dx[:, -1] = arr[:, -1] - arr[:, -2]
    dy[1:-1, :] = (arr[2:, :] - arr[:-2, :]) * np.float32(0.5)
    dy[0, :] = arr[1, :] - arr[0, :]
    dy[-1, :] = arr[-1, :] - arr[-2, :]
    return dx, dy


def grad_mag(arr: np.ndarray) -> np.ndarray:
    dx, dy = grad_xy(arr)
    return np.sqrt(dx * dx + dy * dy).astype(np.float32)


def empty_corr_acc() -> Dict[str, float]:
    return {"count": 0.0, "sum_x": 0.0, "sum_y": 0.0, "sum_x2": 0.0, "sum_y2": 0.0, "sum_xy": 0.0}


def update_corr_acc(acc: Dict[str, float], x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> None:
    valid = mask & np.isfinite(x) & np.isfinite(y)
    count = int(valid.sum())
    if count <= 1:
        return
    xv = x[valid].astype(np.float64, copy=False)
    yv = y[valid].astype(np.float64, copy=False)
    acc["count"] += float(count)
    acc["sum_x"] += float(xv.sum())
    acc["sum_y"] += float(yv.sum())
    acc["sum_x2"] += float(np.square(xv).sum())
    acc["sum_y2"] += float(np.square(yv).sum())
    acc["sum_xy"] += float((xv * yv).sum())


def finalize_corr(acc: Dict[str, float]) -> float:
    n = acc["count"]
    if n <= 1:
        return np.nan
    cov = acc["sum_xy"] - acc["sum_x"] * acc["sum_y"] / n
    var_x = acc["sum_x2"] - acc["sum_x"] * acc["sum_x"] / n
    var_y = acc["sum_y2"] - acc["sum_y"] * acc["sum_y"] / n
    den = np.sqrt(max(var_x, 0.0) * max(var_y, 0.0))
    return float(cov / den) if den > 1e-12 else np.nan


def empty_pattern_acc() -> Dict[str, float]:
    return {"count": 0.0, "sum": 0.0, "sum2": 0.0, "min": np.inf, "max": -np.inf}


def spatial_corr(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    valid = mask & np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) <= 2:
        return np.nan
    xv = x[valid].astype(np.float64, copy=False)
    yv = y[valid].astype(np.float64, copy=False)
    xv = xv - xv.mean()
    yv = yv - yv.mean()
    den = np.sqrt(float(np.square(xv).sum()) * float(np.square(yv).sum()))
    return float((xv * yv).sum() / den) if den > 1e-12 else np.nan


def update_pattern_acc(acc: Dict[str, float], value: float) -> None:
    if not np.isfinite(value):
        return
    acc["count"] += 1.0
    acc["sum"] += float(value)
    acc["sum2"] += float(value * value)
    acc["min"] = min(acc["min"], float(value))
    acc["max"] = max(acc["max"], float(value))


def finalize_pattern_acc(acc: Dict[str, float]) -> Dict[str, float]:
    count = acc["count"]
    if count <= 0:
        return {"pattern_corr_mean": np.nan, "pattern_corr_std": np.nan, "pattern_corr_min": np.nan, "pattern_corr_max": np.nan, "pattern_count": 0.0}
    mean = acc["sum"] / count
    var = max(acc["sum2"] / count - mean * mean, 0.0)
    return {
        "pattern_corr_mean": float(mean),
        "pattern_corr_std": float(np.sqrt(var)),
        "pattern_corr_min": float(acc["min"]),
        "pattern_corr_max": float(acc["max"]),
        "pattern_count": float(count),
    }


def new_map_acc(shape: Tuple[int, int]) -> Dict[str, np.ndarray]:
    return {
        "count": np.zeros(shape, dtype=np.float64),
        "sum_x": np.zeros(shape, dtype=np.float64),
        "sum_y": np.zeros(shape, dtype=np.float64),
        "sum_x2": np.zeros(shape, dtype=np.float64),
        "sum_y2": np.zeros(shape, dtype=np.float64),
        "sum_xy": np.zeros(shape, dtype=np.float64),
    }


def update_map_acc(acc: Dict[str, np.ndarray], x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> None:
    valid = mask & np.isfinite(x) & np.isfinite(y)
    if not valid.any():
        return
    vf = valid.astype(np.float64)
    x0 = np.where(valid, x, 0.0).astype(np.float64, copy=False)
    y0 = np.where(valid, y, 0.0).astype(np.float64, copy=False)
    acc["count"] += vf
    acc["sum_x"] += x0
    acc["sum_y"] += y0
    acc["sum_x2"] += x0 * x0
    acc["sum_y2"] += y0 * y0
    acc["sum_xy"] += x0 * y0


def finalize_map_corr(acc: Dict[str, np.ndarray]) -> np.ndarray:
    n = acc["count"]
    out = np.full_like(n, np.nan, dtype=np.float64)
    valid = n > 1
    cov = np.full_like(n, np.nan, dtype=np.float64)
    var_x = np.full_like(n, np.nan, dtype=np.float64)
    var_y = np.full_like(n, np.nan, dtype=np.float64)
    cov[valid] = acc["sum_xy"][valid] - acc["sum_x"][valid] * acc["sum_y"][valid] / n[valid]
    var_x[valid] = acc["sum_x2"][valid] - acc["sum_x"][valid] * acc["sum_x"][valid] / n[valid]
    var_y[valid] = acc["sum_y2"][valid] - acc["sum_y"][valid] * acc["sum_y"][valid] / n[valid]
    den = np.sqrt(np.maximum(var_x, 0.0) * np.maximum(var_y, 0.0))
    np.divide(cov, den, out=out, where=valid & (den > 1e-12))
    return out


def make_regions(
    tendency: np.ndarray,
    base_grad: np.ndarray,
    valid: np.ndarray,
    coastal: np.ndarray,
) -> Dict[str, np.ndarray]:
    abs_tendency = np.abs(tendency)
    front = np.zeros_like(valid, dtype=bool)
    grad_valid = valid & np.isfinite(base_grad)
    if grad_valid.any():
        threshold = float(np.nanpercentile(base_grad[grad_valid], 80.0))
        front = grad_valid & (base_grad >= threshold)
    return {
        "all": valid,
        "weak_abs_lt_0.2C": valid & (abs_tendency < 0.2),
        "medium_abs_0.2_0.5C": valid & (abs_tendency >= 0.2) & (abs_tendency < 0.5),
        "strong_abs_ge_0.5C": valid & (abs_tendency >= 0.5),
        "strong_warming_ge_0.5C": valid & (tendency >= 0.5),
        "strong_cooling_le_-0.5C": valid & (tendency <= -0.5),
        "front_top20_ssta_grad": front,
        "coastal_proxy": valid & coastal,
        "open_ocean_proxy": valid & ~coastal,
    }


class ProxyCache:
    def __init__(
        self,
        u10: np.ndarray,
        v10: np.ndarray,
        sla: np.ndarray,
        target_sst: np.ndarray,
        proxy_names: Sequence[str],
        max_size: int,
    ) -> None:
        self.u10 = u10
        self.v10 = v10
        self.sla = sla
        self.target_sst = target_sst
        self.proxy_names = set(proxy_names)
        self.max_size = max(1, int(max_size))
        self.cache: OrderedDict[int, Dict[str, np.ndarray]] = OrderedDict()

    def get(self, idx: int) -> Dict[str, np.ndarray]:
        idx = int(idx)
        cached = self.cache.get(idx)
        if cached is not None:
            self.cache.move_to_end(idx)
            return cached
        proxies = self._compute(idx)
        self.cache[idx] = proxies
        if len(self.cache) > self.max_size:
            self.cache.popitem(last=False)
        return proxies

    def _compute(self, idx: int) -> Dict[str, np.ndarray]:
        u = self.u10[idx]
        v = self.v10[idx]
        sla = self.sla[idx]
        sst = self.target_sst[idx]
        du_dx, du_dy = grad_xy(u)
        dv_dx, dv_dy = grad_xy(v)
        dsla_dx, dsla_dy = grad_xy(sla)
        dsst_dx, dsst_dy = grad_xy(sst)

        wind_speed = np.sqrt(u * u + v * v).astype(np.float32)
        wind_curl = (dv_dx - du_dy).astype(np.float32)
        wind_div = (du_dx + dv_dy).astype(np.float32)
        sla_grad = np.sqrt(dsla_dx * dsla_dx + dsla_dy * dsla_dy).astype(np.float32)
        u_geo = (-dsla_dy).astype(np.float32)
        v_geo = dsla_dx.astype(np.float32)
        adv_proxy = (-(u_geo * dsst_dx + v_geo * dsst_dy)).astype(np.float32)

        all_proxies = {
            "u10": u,
            "v10": v,
            "wind_speed": wind_speed,
            "wind_curl": wind_curl,
            "wind_div": wind_div,
            "sla": sla,
            "sla_grad": sla_grad,
            "u_geo": u_geo,
            "v_geo": v_geo,
            "adv_proxy": adv_proxy,
        }
        return {name: value for name, value in all_proxies.items() if name in self.proxy_names}


def build_base_indices(
    times: pd.DatetimeIndex,
    data_cfg: Dict,
    split: str,
    max_lead: int,
    max_lag: int,
    stride: int,
    max_times: Optional[int],
) -> np.ndarray:
    start = times[0] if split == "all" else pd.Timestamp(data_cfg[f"{split}_start"])
    end = times[-1] if split == "all" else pd.Timestamp(data_cfg[f"{split}_end"])
    latest_base = end - pd.Timedelta(days=int(max_lead))
    valid = np.where((times >= start) & (times <= latest_base))[0]
    valid = valid[valid >= int(max_lag)]
    valid = valid[valid + int(max_lead) < len(times)]
    if stride > 1:
        valid = valid[:: int(stride)]
    if max_times is not None:
        valid = valid[: int(max_times)]
    if valid.size == 0:
        raise ValueError("No valid base times found. Check split, lead, lag, and date range.")
    return valid.astype(np.int64)


def finalize_tendency_rows(
    accs: Dict[Tuple[str, int, int], Dict[str, float]],
    pattern_accs: Dict[Tuple[str, int, int], Dict[str, float]],
) -> List[Dict]:
    rows = []
    for key in sorted(accs.keys(), key=lambda item: (item[0], item[1], item[2])):
        proxy, lead, lag = key
        row = {
            "proxy": proxy,
            "lead_day": int(lead),
            "lag_days": int(lag),
            "pearson_corr": finalize_corr(accs[key]),
            "count": accs[key]["count"],
        }
        row.update(finalize_pattern_acc(pattern_accs[key]))
        rows.append(row)
    return rows


def finalize_state_rows(
    accs: Dict[Tuple[str, int], Dict[str, float]],
    pattern_accs: Dict[Tuple[str, int], Dict[str, float]],
) -> List[Dict]:
    rows = []
    for key in sorted(accs.keys(), key=lambda item: (item[0], item[1])):
        proxy, lag = key
        row = {
            "proxy": proxy,
            "lag_days": int(lag),
            "pearson_corr": finalize_corr(accs[key]),
            "count": accs[key]["count"],
        }
        row.update(finalize_pattern_acc(pattern_accs[key]))
        rows.append(row)
    return rows


def best_by_abs_corr(rows: Sequence[Dict], group_keys: Sequence[str]) -> List[Dict]:
    groups: Dict[Tuple, Dict] = {}
    for row in rows:
        value = row.get("pearson_corr", np.nan)
        if not np.isfinite(value):
            continue
        group = tuple(row[key] for key in group_keys)
        current = groups.get(group)
        if current is None or abs(value) > abs(current["pearson_corr"]):
            groups[group] = row
    out = []
    for group, row in sorted(groups.items()):
        item = {key: row[key] for key in group_keys}
        item.update({k: v for k, v in row.items() if k not in item})
        item["abs_pearson_corr"] = abs(row["pearson_corr"])
        out.append(item)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose raw SST/Wind/SLA relationships for ODAM design.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="outputs/data_relationship_diagnosis")
    parser.add_argument("--split", default="train", choices=["train", "val", "test", "all"])
    parser.add_argument("--target-mode", default="auto", choices=["auto", "anomaly", "raw"])
    parser.add_argument("--leads", default="1,3,5,7")
    parser.add_argument("--lags", default="0,1,2,3,5,7,10,14")
    parser.add_argument("--proxies", default=",".join(DEFAULT_PROXIES))
    parser.add_argument("--stride", type=int, default=3, help="Use every Nth base day. Set 1 for full scan.")
    parser.add_argument("--max-times", type=int, default=None, help="Limit number of base days for a quick run.")
    parser.add_argument("--map-lag", type=int, default=0, help="Lag used for spatial correlation maps.")
    parser.add_argument("--proxy-cache-size", type=int, default=64)
    parser.add_argument("--no-spatial-maps", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    variables = data_cfg["variables"]
    output_dir = ensure_dir(args.output)
    maps_dir = ensure_dir(str(output_dir / "maps"))

    leads = parse_int_list(args.leads)
    lags = parse_int_list(args.lags)
    proxies = parse_str_list(args.proxies)
    unknown = sorted(set(proxies) - set(DEFAULT_PROXIES))
    if unknown:
        raise ValueError(f"Unknown proxies: {unknown}. Available proxies: {DEFAULT_PROXIES}")
    if args.map_lag not in lags:
        raise ValueError(f"--map-lag={args.map_lag} must be included in --lags={lags}")
    if min(leads) < 1:
        raise ValueError("All lead days must be positive.")
    if min(lags) < 0:
        raise ValueError("Lag days must be non-negative.")
    if args.stride < 1:
        raise ValueError("--stride must be >= 1.")

    print("Loading SST/Wind/SLA arrays...")
    ds_sst = xr.open_dataset(data_cfg["sst_path"])
    ds_wind = xr.open_dataset(data_cfg["wind_path"])
    ds_sla = xr.open_dataset(data_cfg["sla_path"])
    try:
        sst, sst_times, lat, lon, sst_var = load_var_from_dataset(ds_sst, [variables.get("sst", "sst"), "sst", "ssta"])
        u10, wind_times, wind_lat, wind_lon, u10_var = load_var_from_dataset(ds_wind, [variables.get("u10", "u10"), "u10"])
        v10, wind_times_v, wind_lat_v, wind_lon_v, v10_var = load_var_from_dataset(ds_wind, [variables.get("v10", "v10"), "v10"])
        sla, sla_times, sla_lat, sla_lon, sla_var = load_var_from_dataset(ds_sla, [variables.get("sla", "sla"), "sla"])
    finally:
        ds_sst.close()
        ds_wind.close()
        ds_sla.close()

    if not (sst.shape[-2:] == u10.shape[-2:] == v10.shape[-2:] == sla.shape[-2:]):
        raise ValueError(f"Grid shapes do not match: sst={sst.shape}, u10={u10.shape}, v10={v10.shape}, sla={sla.shape}")
    if not (np.allclose(lat, wind_lat) and np.allclose(lat, wind_lat_v) and np.allclose(lat, sla_lat)):
        raise ValueError("Latitude coordinates do not match after automatic orientation handling.")
    if not (np.allclose(lon, wind_lon) and np.allclose(lon, wind_lon_v) and np.allclose(lon, sla_lon)):
        raise ValueError("Longitude coordinates do not match.")

    (sst, u10, v10, sla), times = align_to_common_time(
        [sst, u10, v10, sla],
        [sst_times, wind_times, wind_times_v, sla_times],
    )
    sst, converted_kelvin = maybe_convert_kelvin_to_celsius(sst)
    target_sst, target_name = apply_sst_anomaly(sst, times, data_cfg, args.target_mode)

    if data_cfg.get("ocean_mask_path"):
        ocean_mask = _load_static_mask(data_cfg["ocean_mask_path"], data_cfg.get("ocean_mask_var", "ocean_mask")).astype(bool)
        if ocean_mask.shape != sst.shape[-2:]:
            raise ValueError(f"Ocean mask shape {ocean_mask.shape} does not match data grid {sst.shape[-2:]}")
    else:
        ocean_mask = np.ones(sst.shape[-2:], dtype=bool)
    coastal = make_coastal_mask(ocean_mask)

    base_indices = build_base_indices(
        times,
        data_cfg,
        args.split,
        max_lead=max(leads),
        max_lag=max(lags),
        stride=args.stride,
        max_times=args.max_times,
    )

    proxy_cache = ProxyCache(u10, v10, sla, target_sst, proxies, args.proxy_cache_size)
    tendency_accs = {(proxy, lead, lag): empty_corr_acc() for proxy in proxies for lead in leads for lag in lags}
    tendency_pattern_accs = {(proxy, lead, lag): empty_pattern_acc() for proxy in proxies for lead in leads for lag in lags}
    region_accs = {
        (proxy, lead, lag, region): empty_corr_acc()
        for proxy in proxies
        for lead in leads
        for lag in lags
        for region in REGION_NAMES
    }
    season_accs = {
        (proxy, lead, lag, season): empty_corr_acc()
        for proxy in proxies
        for lead in leads
        for lag in lags
        for season in SEASONS
    }
    state_accs = {(proxy, lag): empty_corr_acc() for proxy in proxies for lag in lags}
    state_pattern_accs = {(proxy, lag): empty_pattern_acc() for proxy in proxies for lag in lags}
    map_accs: Dict[Tuple[str, int, int], Dict[str, np.ndarray]] = {}
    state_map_accs: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}

    print(f"Analyzing {len(base_indices)} base days, leads={leads}, lags={lags}, stride={args.stride}...")
    for base_idx in tqdm(base_indices, desc="diagnose data relationships"):
        base_idx = int(base_idx)
        base_sst = target_sst[base_idx]
        base_valid = ocean_mask & np.isfinite(base_sst)
        base_grad = grad_mag(base_sst)
        this_season = season_name(times[base_idx])

        state_regions_valid = base_valid
        for lag in lags:
            proxy_idx = base_idx - int(lag)
            if proxy_idx < 0:
                continue
            proxy_maps = proxy_cache.get(proxy_idx)
            for proxy_name, proxy_map in proxy_maps.items():
                state_key = (proxy_name, int(lag))
                state_valid = state_regions_valid & np.isfinite(proxy_map)
                update_corr_acc(state_accs[state_key], proxy_map, base_sst, state_valid)
                update_pattern_acc(state_pattern_accs[state_key], spatial_corr(proxy_map, base_sst, state_valid))
                if not args.no_spatial_maps and int(lag) == int(args.map_lag):
                    state_map_accs.setdefault(state_key, new_map_acc(base_sst.shape))
                    update_map_acc(state_map_accs[state_key], proxy_map, base_sst, state_valid)

        for lead in leads:
            target_idx = base_idx + int(lead)
            if target_idx >= len(times):
                continue
            future_sst = target_sst[target_idx]
            tendency = future_sst - base_sst
            tendency_valid = base_valid & np.isfinite(future_sst) & np.isfinite(tendency)
            regions = make_regions(tendency, base_grad, tendency_valid, coastal)

            for lag in lags:
                proxy_idx = base_idx - int(lag)
                if proxy_idx < 0:
                    continue
                proxy_maps = proxy_cache.get(proxy_idx)
                for proxy_name, proxy_map in proxy_maps.items():
                    key = (proxy_name, int(lead), int(lag))
                    all_valid = regions["all"] & np.isfinite(proxy_map)
                    update_corr_acc(tendency_accs[key], proxy_map, tendency, all_valid)
                    update_pattern_acc(tendency_pattern_accs[key], spatial_corr(proxy_map, tendency, all_valid))
                    for region_name, region_mask in regions.items():
                        update_corr_acc(region_accs[(proxy_name, int(lead), int(lag), region_name)], proxy_map, tendency, region_mask)
                    update_corr_acc(season_accs[(proxy_name, int(lead), int(lag), this_season)], proxy_map, tendency, all_valid)
                    if not args.no_spatial_maps and int(lag) == int(args.map_lag):
                        map_accs.setdefault(key, new_map_acc(tendency.shape))
                        update_map_acc(map_accs[key], proxy_map, tendency, all_valid)

    tendency_rows = finalize_tendency_rows(tendency_accs, tendency_pattern_accs)
    state_rows = finalize_state_rows(state_accs, state_pattern_accs)

    region_rows = []
    for key in sorted(region_accs.keys(), key=lambda item: (item[0], item[1], item[2], item[3])):
        proxy, lead, lag, region = key
        region_rows.append(
            {
                "proxy": proxy,
                "lead_day": int(lead),
                "lag_days": int(lag),
                "region": region,
                "pearson_corr": finalize_corr(region_accs[key]),
                "count": region_accs[key]["count"],
            }
        )
    season_rows = []
    for key in sorted(season_accs.keys(), key=lambda item: (item[0], item[1], item[2], item[3])):
        proxy, lead, lag, season = key
        season_rows.append(
            {
                "proxy": proxy,
                "lead_day": int(lead),
                "lag_days": int(lag),
                "season": season,
                "pearson_corr": finalize_corr(season_accs[key]),
                "count": season_accs[key]["count"],
            }
        )

    best_proxy_by_lead = best_by_abs_corr(tendency_rows, ["lead_day"])
    best_lag_by_proxy = best_by_abs_corr(tendency_rows, ["proxy"])
    best_proxy_by_region = best_by_abs_corr(region_rows, ["region", "lead_day"])
    best_state_by_proxy = best_by_abs_corr(state_rows, ["proxy"])

    pattern_rows = []
    for row in tendency_rows:
        pattern_rows.append(
            {
                "target": f"{target_name}_tendency",
                "proxy": row["proxy"],
                "lead_day": row["lead_day"],
                "lag_days": row["lag_days"],
                "pattern_corr_mean": row["pattern_corr_mean"],
                "pattern_corr_std": row["pattern_corr_std"],
                "pattern_corr_min": row["pattern_corr_min"],
                "pattern_corr_max": row["pattern_corr_max"],
                "pattern_count": row["pattern_count"],
            }
        )
    for row in state_rows:
        pattern_rows.append(
            {
                "target": target_name,
                "proxy": row["proxy"],
                "lead_day": 0,
                "lag_days": row["lag_days"],
                "pattern_corr_mean": row["pattern_corr_mean"],
                "pattern_corr_std": row["pattern_corr_std"],
                "pattern_corr_min": row["pattern_corr_min"],
                "pattern_corr_max": row["pattern_corr_max"],
                "pattern_count": row["pattern_count"],
            }
        )

    write_csv(output_dir / "proxy_lead_lag_correlation.csv", tendency_rows)
    write_csv(output_dir / "proxy_ssta_correlation.csv", state_rows)
    write_csv(output_dir / "region_correlation.csv", region_rows)
    write_csv(output_dir / "season_correlation.csv", season_rows)
    write_csv(output_dir / "spatial_pattern_correlation.csv", pattern_rows)
    write_csv(output_dir / "best_proxy_by_lead.csv", best_proxy_by_lead)
    write_csv(output_dir / "best_lag_by_proxy.csv", best_lag_by_proxy)
    write_csv(output_dir / "best_proxy_by_region.csv", best_proxy_by_region)
    write_csv(output_dir / "best_state_lag_by_proxy.csv", best_state_by_proxy)

    save_heatmap(
        output_dir / "proxy_lead_lag_heatmap.png",
        tendency_rows,
        proxies,
        leads,
        lags,
        "pearson_corr",
        f"corr(proxy(t-lag), {target_name} tendency)",
    )
    save_state_heatmap(
        output_dir / "proxy_ssta_lag_heatmap.png",
        state_rows,
        proxies,
        lags,
        "pearson_corr",
        f"corr(proxy(t-lag), {target_name}(t))",
    )

    if not args.no_spatial_maps:
        for key, acc in map_accs.items():
            proxy, lead, lag = key
            corr_map = finalize_map_corr(acc)
            save_map(
                maps_dir / f"corr_{proxy}_tendency_lead{lead}_lag{lag}.png",
                corr_map,
                f"{proxy} vs {target_name} tendency day {lead}, lag {lag}",
                vmin=-0.5,
                vmax=0.5,
            )
        for key, acc in state_map_accs.items():
            proxy, lag = key
            corr_map = finalize_map_corr(acc)
            save_map(
                maps_dir / f"corr_{proxy}_{target_name}_lag{lag}.png",
                corr_map,
                f"{proxy} vs {target_name}, lag {lag}",
                vmin=-0.5,
                vmax=0.5,
            )

    best_overall = max(
        [row for row in tendency_rows if np.isfinite(row["pearson_corr"])],
        key=lambda row: abs(row["pearson_corr"]),
        default=None,
    )
    best_state = max(
        [row for row in state_rows if np.isfinite(row["pearson_corr"])],
        key=lambda row: abs(row["pearson_corr"]),
        default=None,
    )
    strong_best = max(
        [row for row in region_rows if row["region"] == "strong_abs_ge_0.5C" and np.isfinite(row["pearson_corr"])],
        key=lambda row: abs(row["pearson_corr"]),
        default=None,
    )
    warming_best = max(
        [row for row in region_rows if row["region"] == "strong_warming_ge_0.5C" and np.isfinite(row["pearson_corr"])],
        key=lambda row: abs(row["pearson_corr"]),
        default=None,
    )
    cooling_best = max(
        [row for row in region_rows if row["region"] == "strong_cooling_le_-0.5C" and np.isfinite(row["pearson_corr"])],
        key=lambda row: abs(row["pearson_corr"]),
        default=None,
    )

    summary = {
        "config": str(args.config),
        "split": args.split,
        "target": target_name,
        "converted_kelvin_to_celsius": bool(converted_kelvin),
        "time_range": {
            "first_common_time": str(times[0].date()),
            "last_common_time": str(times[-1].date()),
            "num_common_days": int(len(times)),
            "num_analyzed_base_days": int(len(base_indices)),
            "first_analyzed_base_time": str(times[int(base_indices[0])].date()),
            "last_analyzed_base_time": str(times[int(base_indices[-1])].date()),
        },
        "grid": {"height": int(sst.shape[-2]), "width": int(sst.shape[-1]), "ocean_points": int(ocean_mask.sum())},
        "variables": {"sst": sst_var, "u10": u10_var, "v10": v10_var, "sla": sla_var},
        "leads": leads,
        "lags": lags,
        "proxies": proxies,
        "stride": int(args.stride),
        "map_lag": int(args.map_lag),
        "best_overall_tendency_relation": best_overall,
        "best_state_relation": best_state,
        "best_strong_tendency_relation": strong_best,
        "best_strong_warming_relation": warming_best,
        "best_strong_cooling_relation": cooling_best,
        "output_files": {
            "proxy_lead_lag_correlation": str(output_dir / "proxy_lead_lag_correlation.csv"),
            "proxy_ssta_correlation": str(output_dir / "proxy_ssta_correlation.csv"),
            "region_correlation": str(output_dir / "region_correlation.csv"),
            "season_correlation": str(output_dir / "season_correlation.csv"),
            "spatial_pattern_correlation": str(output_dir / "spatial_pattern_correlation.csv"),
            "maps": str(maps_dir),
        },
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n========== 数据关系诊断总结 ==========")
    print(f"分析集合: {args.split}")
    print(f"分析目标: {target_name} tendency；同时输出 {target_name} 状态相关")
    print(f"共同时间范围: {summary['time_range']['first_common_time']} 至 {summary['time_range']['last_common_time']}")
    print(f"实际分析 base days: {len(base_indices)}，stride={args.stride}")
    if converted_kelvin:
        print("SST 单位提示: 检测到 Kelvin 量级，脚本已临时转换为摄氏度用于本次诊断。")
    if best_overall is not None:
        print(
            "整体 tendency 最强关系: "
            f"{best_overall['proxy']} lag={best_overall['lag_days']} lead={best_overall['lead_day']} "
            f"corr={best_overall['pearson_corr']:.4f}"
        )
    if best_state is not None:
        print(
            "SSTA 状态最强关系: "
            f"{best_state['proxy']} lag={best_state['lag_days']} corr={best_state['pearson_corr']:.4f}"
        )
    if strong_best is not None:
        print(
            "强变化区最强关系: "
            f"{strong_best['proxy']} lag={strong_best['lag_days']} lead={strong_best['lead_day']} "
            f"corr={strong_best['pearson_corr']:.4f}"
        )
    if warming_best is not None:
        print(
            "强升温区最强关系: "
            f"{warming_best['proxy']} lag={warming_best['lag_days']} lead={warming_best['lead_day']} "
            f"corr={warming_best['pearson_corr']:.4f}"
        )
    if cooling_best is not None:
        print(
            "强降温区最强关系: "
            f"{cooling_best['proxy']} lag={cooling_best['lag_days']} lead={cooling_best['lead_day']} "
            f"corr={cooling_best['pearson_corr']:.4f}"
        )

    if best_overall is not None and abs(best_overall["pearson_corr"]) < 0.15 and strong_best is not None and abs(strong_best["pearson_corr"]) >= 0.25:
        print("诊断建议: 整体线性相关不强，但强变化区更明显，ODAM 更适合做区域/事件门控，而不是全场强耦合。")
    elif best_overall is not None and abs(best_overall["pearson_corr"]) >= 0.25:
        print("诊断建议: 存在较明确的全局 lead-lag 关系，可以考虑让 ODAM 更深参与主干特征调制。")
    else:
        print("诊断建议: wind/SLA 与目标变化的线性关系偏弱，后续应重点看区域、季节和 pattern 结果，再决定是否继续强化 ODAM。")
    print(f"输出目录: {output_dir}")
    print("======================================\n")


if __name__ == "__main__":
    main()

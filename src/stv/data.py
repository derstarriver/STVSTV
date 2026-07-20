from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import xarray as xr


_ARRAY_CACHE: Dict[Tuple[str, str], np.ndarray] = {}


def _first_existing_var(ds: xr.Dataset, candidates: Sequence[str]) -> str:
    for name in candidates:
        if name in ds:
            return name
    raise KeyError(f"None of variables {candidates} were found. Available: {list(ds.data_vars)}")


def _time_coord(ds: xr.Dataset) -> str:
    for name in ("time", "valid_time"):
        if name in ds.coords:
            return name
    for name in ds.coords:
        if "time" in name.lower():
            return name
    raise KeyError(f"No time coordinate found. Coordinates: {list(ds.coords)}")


def _lat_coord(ds: xr.Dataset) -> Optional[str]:
    for name in ("lat", "latitude"):
        if name in ds.coords:
            return name
    return None


def _lon_coord(ds: xr.Dataset) -> Optional[str]:
    for name in ("lon", "longitude"):
        if name in ds.coords:
            return name
    return None


def _day_of_year_365(time: pd.Timestamp) -> int:
    """Map dates to a 365-day calendar; Feb 29 shares Feb 28 climatology."""
    time = pd.Timestamp(time)
    doy = int(time.dayofyear)
    if time.is_leap_year:
        if time.month == 2 and time.day == 29:
            return 59
        if doy > 60:
            return doy - 1
    return doy


def _load_slice(ds: xr.Dataset, var: str, time_name: str, start: int, length: int) -> np.ndarray:
    arr = ds[var].isel({time_name: slice(start, start + length)}).values.astype(np.float32)
    lat_name = _lat_coord(ds)
    if lat_name is not None:
        lat = ds[lat_name].values
        if len(lat) > 1 and lat[0] > lat[-1]:
            arr = arr[:, ::-1, :]
    return arr


def _load_full_array(ds: xr.Dataset, var: str) -> np.ndarray:
    source = ds.encoding.get("source", "")
    key = (str(source), var)
    if key not in _ARRAY_CACHE:
        arr = ds[var].values.astype(np.float32)
        lat_name = _lat_coord(ds)
        if lat_name is not None:
            lat = ds[lat_name].values
            if len(lat) > 1 and lat[0] > lat[-1]:
                arr = arr[:, ::-1, :]
        _ARRAY_CACHE[key] = arr
    return _ARRAY_CACHE[key]


def _load_static_mask(path: str, var_name: str) -> np.ndarray:
    ds = xr.open_dataset(path)
    try:
        var = _first_existing_var(ds, [var_name, "ocean_mask", "mask", "land_sea_mask"])
        arr = ds[var].values.astype(np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Ocean mask must be 2D, got shape={arr.shape} from {path}:{var}")
        lat_name = _lat_coord(ds)
        if lat_name is not None:
            lat = ds[lat_name].values
            if len(lat) > 1 and lat[0] > lat[-1]:
                arr = arr[::-1, :]
        return (arr > 0).astype(np.float32)
    finally:
        ds.close()


def _load_daily_climatology(path: str, var_name: str) -> np.ndarray:
    ds = xr.open_dataset(path)
    try:
        var = _first_existing_var(ds, [var_name, "sst_climatology", "climatology", "sst"])
        da = ds[var]
        day_dim = None
        for dim in da.dims:
            if dim.lower() in {"dayofyear", "day_of_year", "doy", "day"}:
                day_dim = dim
                break
        if day_dim is None:
            day_dim = da.dims[0]

        lat_name = _lat_coord(ds)
        lon_name = _lon_coord(ds)
        if lat_name in da.dims and lon_name in da.dims:
            da = da.transpose(day_dim, lat_name, lon_name)
        elif da.ndim != 3:
            raise ValueError(f"Daily climatology must be 3D, got shape={da.shape} from {path}:{var}")

        arr = da.values.astype(np.float32)
        if arr.shape[0] != 365:
            raise ValueError(f"Daily climatology must have 365 days, got shape={arr.shape} from {path}:{var}")
        if lat_name is not None:
            lat = ds[lat_name].values
            if len(lat) > 1 and lat[0] > lat[-1]:
                arr = arr[:, ::-1, :]
        return arr
    finally:
        ds.close()


@dataclass
class ChannelStats:
    mean: np.ndarray
    std: np.ndarray


class NetCDFSequenceDataset(Dataset):
    """Sliding-window NetCDF dataset for SST prediction.

    Returned tensors:
        x:    (T, C, H, W)
        y:    (M, 1, H, W)
        mask: (M, 1, H, W)
    """

    def __init__(
        self,
        cfg: Dict,
        split: str,
        channel_names: Sequence[str],
        stats: Optional[ChannelStats] = None,
    ) -> None:
        self.cfg = cfg
        self.split = split
        self.input_len = int(cfg["input_len"])
        self.pred_len = int(cfg["pred_len"])
        self.channel_names = list(channel_names)
        self.stats = stats
        self.preload = bool(cfg.get("preload", False))
        self.use_sst_anomaly = bool(cfg.get("use_sst_anomaly", False))

        variables = cfg["variables"]
        self.ds_sst = xr.open_dataset(cfg["sst_path"])
        self.ds_wind = xr.open_dataset(cfg["wind_path"])
        self.ds_sla = xr.open_dataset(cfg["sla_path"])
        self.ds_heat = xr.open_dataset(cfg["heat_path"]) if cfg.get("heat_path") else None
        self.ocean_mask = None
        if cfg.get("ocean_mask_path"):
            self.ocean_mask = _load_static_mask(cfg["ocean_mask_path"], cfg.get("ocean_mask_var", "ocean_mask"))
        self.sst_climatology = None
        if self.use_sst_anomaly:
            if not cfg.get("climatology_path"):
                raise ValueError("data.use_sst_anomaly=true requires data.climatology_path")
            self.sst_climatology = _load_daily_climatology(
                cfg["climatology_path"],
                cfg.get("climatology_var", "sst_climatology"),
            )

        self.sources: Dict[str, Tuple[xr.Dataset, str, str]] = {}
        self._register("sst", self.ds_sst, [variables.get("sst", "sst"), "sst", "ssta"])
        self._register("u10", self.ds_wind, [variables.get("u10", "u10"), "u10"])
        self._register("v10", self.ds_wind, [variables.get("v10", "v10"), "v10"])
        self._register("sla", self.ds_sla, [variables.get("sla", "sla"), "sla"])
        if self.ds_heat is not None:
            for key in ("ssr", "str", "slhf", "sshf"):
                self._register(key, self.ds_heat, [variables.get(key, key), key])

        missing = [c for c in self.channel_names if c not in self.sources]
        if missing:
            raise KeyError(f"Requested channels are missing from opened datasets: {missing}")

        self.time_name = self.sources["sst"][2]
        self.times = pd.to_datetime(self.ds_sst[self.time_name].values).normalize()
        self.indices = self._build_indices(split)
        self.preloaded: Dict[str, np.ndarray] = {}
        if self.preload:
            self._preload_arrays()

    def _register(self, logical_name: str, ds: xr.Dataset, candidates: Sequence[str]) -> None:
        var = _first_existing_var(ds, candidates)
        self.sources[logical_name] = (ds, var, _time_coord(ds))

    def _build_indices(self, split: str) -> List[int]:
        start = pd.Timestamp(self.cfg[f"{split}_start"])
        end = pd.Timestamp(self.cfg[f"{split}_end"])
        target_start = self.times + pd.Timedelta(days=1)
        valid = []
        max_i = len(self.times) - self.input_len - self.pred_len
        for i in range(max_i + 1):
            first_target_date = target_start[i + self.input_len - 1]
            last_target_date = first_target_date + pd.Timedelta(days=self.pred_len - 1)
            if first_target_date >= start and last_target_date <= end:
                valid.append(i)
        if not valid:
            raise ValueError(f"No samples found for split={split}. Check split dates.")
        return valid

    def __len__(self) -> int:
        return len(self.indices)

    def _preload_arrays(self) -> None:
        for name in sorted(set(self.channel_names + ["sst"])):
            ds, var, _ = self.sources[name]
            self.preloaded[name] = _load_full_array(ds, var)

    def _read_channel(self, name: str, start: int, length: int) -> np.ndarray:
        if name in self.preloaded:
            return self.preloaded[name][start : start + length]
        ds, var, time_name = self.sources[name]
        return _load_slice(ds, var, time_name, start, length)

    def _read_climatology(self, start: int, length: int) -> np.ndarray:
        if self.sst_climatology is None:
            raise RuntimeError("SST climatology has not been loaded.")
        doys = [_day_of_year_365(self.times[start + offset]) - 1 for offset in range(length)]
        return self.sst_climatology[np.asarray(doys, dtype=np.int64)]

    def _read_model_channel(self, name: str, start: int, length: int) -> np.ndarray:
        arr = self._read_channel(name, start, length)
        if name == "sst" and self.use_sst_anomaly:
            arr = arr - self._read_climatology(start, length)
        return arr

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = self.indices[idx]
        channels = [self._read_model_channel(name, start, self.input_len) for name in self.channel_names]
        x = np.stack(channels, axis=1)  # T, C, H, W
        y = self._read_channel("sst", start + self.input_len, self.pred_len)[:, None, :, :]
        last_sst = self._read_channel("sst", start + self.input_len - 1, 1)[0][None, :, :]
        target_climatology = None
        last_sst_climatology = None
        if self.use_sst_anomaly:
            target_climatology = self._read_climatology(start + self.input_len, self.pred_len)[:, None, :, :]
            last_sst_climatology = self._read_climatology(start + self.input_len - 1, 1)[0][None, :, :]
            y = y - target_climatology
            last_sst = last_sst - last_sst_climatology

        mask = np.isfinite(y).astype(np.float32)
        if self.ocean_mask is not None:
            if self.ocean_mask.shape != y.shape[-2:]:
                raise ValueError(f"Ocean mask shape {self.ocean_mask.shape} does not match target shape {y.shape[-2:]}")
            mask = mask * self.ocean_mask[None, None, :, :]
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        last_sst = np.nan_to_num(last_sst, nan=0.0, posinf=0.0, neginf=0.0)

        if self.stats is not None:
            mean = self.stats.mean[None, :, None, None]
            std = self.stats.std[None, :, None, None]
            x = (x - mean) / std

        sample = {
            "x": torch.from_numpy(x.astype(np.float32)),
            "y": torch.from_numpy(y.astype(np.float32)),
            "mask": torch.from_numpy(mask.astype(np.float32)),
            "last_sst": torch.from_numpy(last_sst.astype(np.float32)),
        }
        if target_climatology is not None and last_sst_climatology is not None:
            target_climatology = np.nan_to_num(target_climatology, nan=0.0, posinf=0.0, neginf=0.0)
            last_sst_climatology = np.nan_to_num(last_sst_climatology, nan=0.0, posinf=0.0, neginf=0.0)
            sample["target_climatology"] = torch.from_numpy(target_climatology.astype(np.float32))
            sample["last_sst_climatology"] = torch.from_numpy(last_sst_climatology.astype(np.float32))
        return sample


def compute_channel_stats(
    dataset: NetCDFSequenceDataset,
    max_samples: Optional[int] = None,
) -> ChannelStats:
    n = len(dataset) if max_samples is None else min(len(dataset), int(max_samples))
    sums = np.zeros(len(dataset.channel_names), dtype=np.float64)
    sq_sums = np.zeros(len(dataset.channel_names), dtype=np.float64)
    counts = np.zeros(len(dataset.channel_names), dtype=np.float64)

    for j in range(n):
        start = dataset.indices[j]
        for c, name in enumerate(dataset.channel_names):
            arr = dataset._read_model_channel(name, start, dataset.input_len)
            valid = np.isfinite(arr)
            if dataset.ocean_mask is not None:
                valid = valid & (dataset.ocean_mask[None, :, :] > 0)
            vals = arr[valid].astype(np.float64)
            sums[c] += vals.sum()
            sq_sums[c] += np.square(vals).sum()
            counts[c] += vals.size

    mean = sums / np.maximum(counts, 1.0)
    var = sq_sums / np.maximum(counts, 1.0) - np.square(mean)
    std = np.sqrt(np.maximum(var, 1e-6))
    return ChannelStats(mean=mean.astype(np.float32), std=std.astype(np.float32))


def compute_strong_tendency_sample_weights(
    dataset: NetCDFSequenceDataset,
    threshold: float = 0.5,
    alpha: float = 2.0,
    power: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    scores = np.zeros(len(dataset), dtype=np.float32)
    threshold = float(threshold)
    for j, start in enumerate(dataset.indices):
        last_sst = dataset._read_channel("sst", start + dataset.input_len - 1, 1)[0]
        target = dataset._read_channel("sst", start + dataset.input_len, dataset.pred_len)
        valid = np.isfinite(target) & np.isfinite(last_sst[None, :, :])
        if dataset.ocean_mask is not None:
            valid = valid & (dataset.ocean_mask[None, :, :] > 0)
        valid_count = int(valid.sum())
        if valid_count <= 0:
            scores[j] = 0.0
            continue
        strong = valid & (np.abs(target - last_sst[None, :, :]) >= threshold)
        scores[j] = float(strong.sum() / valid_count)

    max_score = float(scores.max())
    if max_score > 0:
        scaled = np.power(scores / max_score, float(power))
    else:
        scaled = scores
    weights = 1.0 + float(alpha) * scaled
    return weights.astype(np.float32), scores


def build_channel_names(cfg: Dict) -> List[str]:
    names = list(cfg["model"]["input_channels"])
    if cfg["model"].get("use_heat_budget") and cfg["data"].get("heat_path"):
        for name in cfg["model"].get("heat_channels", []):
            if name not in names:
                names.append(name)
    return names

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def _oriented_coord_values(ds: xr.Dataset, coord_name: Optional[str]) -> Optional[np.ndarray]:
    if coord_name is None:
        return None
    values = ds[coord_name].values.astype(np.float32)
    if values.ndim != 1:
        return None
    if len(values) > 1 and values[0] > values[-1]:
        values = values[::-1]
    return values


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


def _external_entry_path_and_var(entry: Any) -> Tuple[str, Optional[str]]:
    if isinstance(entry, dict):
        path = entry.get("path")
        if not path:
            raise ValueError(f"External variable entry must define a path, got {entry!r}")
        return str(path), entry.get("var")
    return str(entry), None


def _unique_candidates(*values: Optional[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        if value is None:
            continue
        value = str(value)
        if value and value not in out:
            out.append(value)
    return out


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
        needed_channels = set(self.channel_names)
        self.future_forcing_channels = list(cfg.get("return_future_forcing_channels", []))
        self.future_wind_proxy_channels = list(cfg.get("return_future_wind_proxy_channels", []))
        self.external_paths_cfg = cfg.get("external_paths", {}) or {}
        if not isinstance(self.external_paths_cfg, dict):
            raise ValueError("data.external_paths must be a mapping from channel name to path or {path, var}.")
        self.external_path = cfg.get("external_path")
        needs_wind = bool({"u10", "v10"} & needed_channels)
        needs_wind = needs_wind or bool({"u10", "v10"} & set(self.future_forcing_channels))
        needs_wind = needs_wind or bool(self.future_wind_proxy_channels)
        needs_sla = "sla" in needed_channels
        heat_channel_names = {"ssr", "str", "slhf", "sshf"}
        needs_heat = bool(heat_channel_names & needed_channels)

        self.ds_sst = xr.open_dataset(cfg["sst_path"])
        if needs_wind and not cfg.get("wind_path"):
            raise ValueError("Wind channels were requested but data.wind_path is not set.")
        if needs_sla and not cfg.get("sla_path"):
            raise ValueError("SLA channel was requested but data.sla_path is not set.")
        heat_missing_external = [
            name
            for name in sorted(heat_channel_names & needed_channels)
            if name not in self.external_paths_cfg and not self.external_path
        ]
        if needs_heat and not cfg.get("heat_path") and heat_missing_external:
            raise ValueError("Heat-budget channels were requested but data.heat_path is not set.")
        self.ds_wind = xr.open_dataset(cfg["wind_path"]) if needs_wind else None
        self.ds_sla = xr.open_dataset(cfg["sla_path"]) if needs_sla else None
        self.ds_heat = xr.open_dataset(cfg["heat_path"]) if needs_heat and cfg.get("heat_path") else None
        self.ds_external_by_path: Dict[str, xr.Dataset] = {}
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
        if self.ds_wind is not None:
            if "u10" in needed_channels or "u10" in self.future_forcing_channels or self.future_wind_proxy_channels:
                self._register("u10", self.ds_wind, [variables.get("u10", "u10"), "u10"])
            if "v10" in needed_channels or "v10" in self.future_forcing_channels or self.future_wind_proxy_channels:
                self._register("v10", self.ds_wind, [variables.get("v10", "v10"), "v10"])
        if self.ds_sla is not None:
            self._register("sla", self.ds_sla, [variables.get("sla", "sla"), "sla"])
        if self.ds_heat is not None:
            for key in ("ssr", "str", "slhf", "sshf"):
                if key in needed_channels:
                    self._register(key, self.ds_heat, [variables.get(key, key), key])

        known_direct_channels = {"sst", "u10", "v10", "sla", *heat_channel_names}
        missing_before_external = [c for c in self.channel_names if c not in self.sources]
        for name in missing_before_external:
            if name in known_direct_channels and name not in self.external_paths_cfg and not self.external_path:
                continue
            self._register_external_channel(name, variables)

        missing = [c for c in self.channel_names if c not in self.sources]
        if missing:
            raise KeyError(
                f"Requested channels are missing from opened datasets: {missing}. "
                "For additional ERA5 variables, set data.external_paths.<channel> or data.external_path."
            )

        self.time_name = self.sources["sst"][2]
        self.times = pd.to_datetime(self.ds_sst[self.time_name].values).normalize()
        self.lat_values = _oriented_coord_values(self.ds_sst, _lat_coord(self.ds_sst))
        self.lon_values = _oriented_coord_values(self.ds_sst, _lon_coord(self.ds_sst))
        if self.ds_external_by_path:
            external_dataset_ids = {id(ds) for ds in self.ds_external_by_path.values()}
            for name, (ds, _, time_name) in self.sources.items():
                if id(ds) not in external_dataset_ids:
                    continue
                source_times = pd.to_datetime(ds[time_name].values).normalize()
                if len(source_times) != len(self.times) or not np.array_equal(source_times, self.times):
                    raise ValueError(
                        f"External channel {name!r} time axis does not exactly match SST. "
                        "Prepare it with scripts/prepare_external_variable_collection.py over the same date range."
                    )
        self.indices = self._build_indices(split)
        self.preloaded: Dict[str, np.ndarray] = {}
        if self.preload:
            self._preload_arrays()

    def _register(self, logical_name: str, ds: xr.Dataset, candidates: Sequence[str]) -> None:
        var = _first_existing_var(ds, candidates)
        self.sources[logical_name] = (ds, var, _time_coord(ds))

    def _register_external_channel(self, logical_name: str, variables: Dict[str, str]) -> None:
        if logical_name in self.external_paths_cfg:
            path, var_override = _external_entry_path_and_var(self.external_paths_cfg[logical_name])
        elif self.external_path:
            path, var_override = str(self.external_path), None
        else:
            raise KeyError(f"No external source configured for channel {logical_name!r}.")

        normalized_path = str(Path(path).expanduser())
        if normalized_path not in self.ds_external_by_path:
            self.ds_external_by_path[normalized_path] = xr.open_dataset(normalized_path)
        ds = self.ds_external_by_path[normalized_path]
        candidates = _unique_candidates(var_override, variables.get(logical_name, logical_name), logical_name)
        self._register(logical_name, ds, candidates)

    def _build_indices(self, split: str) -> List[int]:
        start = pd.Timestamp(self.cfg[f"{split}_start"])
        end = pd.Timestamp(self.cfg[f"{split}_end"])
        stride = int(self.cfg.get(f"{split}_stride", self.cfg.get("window_stride", 1)))
        if stride < 1:
            raise ValueError(f"{split}_stride/window_stride must be >= 1, got {stride}.")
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
        if stride > 1:
            valid = valid[::stride]
        return valid

    def __len__(self) -> int:
        return len(self.indices)

    def _preload_arrays(self) -> None:
        preload_names = set(self.channel_names + ["sst"] + self.future_forcing_channels)
        if self.future_wind_proxy_channels:
            preload_names.update(["u10", "v10"])
        for name in sorted(preload_names):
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

    def _sst_gradient_unit(self, start: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sst = self._read_channel("sst", start, 1)[0]
        valid = np.isfinite(sst)
        fill = float(np.nanmean(sst)) if np.any(valid) else 0.0
        field = np.where(valid, sst, fill).astype(np.float32)

        height, width = field.shape
        if self.lat_values is not None and len(self.lat_values) == height:
            dlat = np.diff(self.lat_values.astype(np.float64))
            dy_km = float(np.nanmedian(np.abs(dlat))) * 111.32 if dlat.size else 111.32
            lat = self.lat_values.astype(np.float64)
        else:
            dy_km = 111.32
            lat = np.zeros(height, dtype=np.float64)
        if self.lon_values is not None and len(self.lon_values) == width:
            dlon = np.diff(self.lon_values.astype(np.float64))
            dlon_deg = float(np.nanmedian(np.abs(dlon))) if dlon.size else 1.0
        else:
            dlon_deg = 1.0
        dy_km = max(dy_km, 1e-3)
        dx_km = np.maximum(np.cos(np.deg2rad(lat)) * 111.32 * dlon_deg, 1e-3).astype(np.float32)

        grad_y = np.gradient(field, dy_km, axis=0).astype(np.float32)
        grad_x = (np.gradient(field, axis=1).astype(np.float32) / dx_km[:, None]).astype(np.float32)
        grad_abs = np.sqrt(np.square(grad_x) + np.square(grad_y) + 1e-12).astype(np.float32)
        unit_x = np.where(valid, grad_x / (grad_abs + 1e-6), 0.0).astype(np.float32)
        unit_y = np.where(valid, grad_y / (grad_abs + 1e-6), 0.0).astype(np.float32)
        grad_abs = np.where(valid, grad_abs, 0.0).astype(np.float32)
        return unit_x, unit_y, grad_abs

    def _future_wind_proxy_parts(self, start: int, length: int) -> List[np.ndarray]:
        u10 = self._read_channel("u10", start, length)
        v10 = self._read_channel("v10", start, length)
        speed = np.sqrt(np.square(u10) + np.square(v10) + 1e-6).astype(np.float32)
        stress = np.square(speed).astype(np.float32)
        lead_count = np.arange(1, length + 1, dtype=np.float32)[:, None, None]
        speed_safe = np.maximum(speed, 1e-3)

        prev_speed = self._read_channel("u10", start - 1, 1)
        prev_v = self._read_channel("v10", start - 1, 1)
        prev_speed = np.sqrt(np.square(prev_speed[0]) + np.square(prev_v[0]) + 1e-6).astype(np.float32)

        supported = {
            "speed",
            "wind_speed",
            "cumulative_speed",
            "cum_speed",
            "stress",
            "wind_stress",
            "stress_proxy",
            "cumulative_stress",
            "cum_stress",
            "direction_u",
            "direction_v",
            "wind_dir_u",
            "wind_dir_v",
            "stress_u",
            "stress_v",
            "wind_stress_u",
            "wind_stress_v",
            "cumulative_stress_u",
            "cumulative_stress_v",
            "cum_stress_u",
            "cum_stress_v",
            "wind_grad_alignment",
            "gradient_alignment",
            "wind_gradient_projection",
            "wind_grad_projection",
            "wind_down_gradient_speed",
            "speed_tendency",
            "speed_change",
            "cumulative_speed_tendency",
            "cum_speed_tendency",
        }
        bad = [name for name in self.future_wind_proxy_channels if name not in supported]
        if bad:
            raise ValueError(
                "Unsupported data.return_future_wind_proxy_channels entries "
                f"{bad}. Supported: {sorted(supported)}"
            )

        cumulative_speed = None
        cumulative_stress = None
        stress_u = None
        stress_v = None
        cumulative_stress_u = None
        cumulative_stress_v = None
        gradient_projection = None
        gradient_alignment = None
        speed_tendency = None
        parts: List[np.ndarray] = []
        for name in self.future_wind_proxy_channels:
            if name in {"speed", "wind_speed"}:
                parts.append(speed)
            elif name in {"stress", "wind_stress", "stress_proxy"}:
                parts.append(stress)
            elif name in {"direction_u", "wind_dir_u"}:
                parts.append((u10 / speed_safe).astype(np.float32))
            elif name in {"direction_v", "wind_dir_v"}:
                parts.append((v10 / speed_safe).astype(np.float32))
            elif name in {"stress_u", "wind_stress_u"}:
                if stress_u is None:
                    stress_u = (speed * u10).astype(np.float32)
                parts.append(stress_u)
            elif name in {"stress_v", "wind_stress_v"}:
                if stress_v is None:
                    stress_v = (speed * v10).astype(np.float32)
                parts.append(stress_v)
            elif name in {"cumulative_speed", "cum_speed"}:
                if cumulative_speed is None:
                    cumulative_speed = np.cumsum(speed, axis=0) / lead_count
                parts.append(cumulative_speed.astype(np.float32))
            elif name in {"cumulative_stress", "cum_stress"}:
                if cumulative_stress is None:
                    cumulative_stress = np.cumsum(stress, axis=0) / lead_count
                parts.append(cumulative_stress.astype(np.float32))
            elif name in {"cumulative_stress_u", "cum_stress_u"}:
                if stress_u is None:
                    stress_u = (speed * u10).astype(np.float32)
                if cumulative_stress_u is None:
                    cumulative_stress_u = np.cumsum(stress_u, axis=0) / lead_count
                parts.append(cumulative_stress_u.astype(np.float32))
            elif name in {"cumulative_stress_v", "cum_stress_v"}:
                if stress_v is None:
                    stress_v = (speed * v10).astype(np.float32)
                if cumulative_stress_v is None:
                    cumulative_stress_v = np.cumsum(stress_v, axis=0) / lead_count
                parts.append(cumulative_stress_v.astype(np.float32))
            elif name in {"wind_grad_alignment", "gradient_alignment"}:
                if gradient_alignment is None:
                    unit_x, unit_y, _ = self._sst_gradient_unit(start - 1)
                    gradient_projection = (u10 * unit_x[None, :, :] + v10 * unit_y[None, :, :]).astype(np.float32)
                    gradient_alignment = (gradient_projection / speed_safe).astype(np.float32)
                parts.append(gradient_alignment)
            elif name in {"wind_gradient_projection", "wind_grad_projection", "wind_down_gradient_speed"}:
                if gradient_projection is None:
                    unit_x, unit_y, _ = self._sst_gradient_unit(start - 1)
                    gradient_projection = (u10 * unit_x[None, :, :] + v10 * unit_y[None, :, :]).astype(np.float32)
                parts.append(gradient_projection)
            elif name in {"speed_tendency", "speed_change"}:
                if speed_tendency is None:
                    previous = np.concatenate([prev_speed[None], speed[:-1]], axis=0)
                    speed_tendency = speed - previous
                parts.append(speed_tendency.astype(np.float32))
            elif name in {"cumulative_speed_tendency", "cum_speed_tendency"}:
                if speed_tendency is None:
                    previous = np.concatenate([prev_speed[None], speed[:-1]], axis=0)
                    speed_tendency = speed - previous
                parts.append((np.cumsum(speed_tendency, axis=0) / lead_count).astype(np.float32))
        return parts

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
        target_times = [self.times[start + self.input_len + offset] for offset in range(self.pred_len)]
        doys = np.asarray([_day_of_year_365(time) for time in target_times], dtype=np.float32)
        months = np.asarray([pd.Timestamp(time).month for time in target_times], dtype=np.float32)
        lead_norm = (np.arange(1, self.pred_len + 1, dtype=np.float32) / max(float(self.pred_len), 1.0)).astype(np.float32)
        sample["target_doy_sin"] = torch.from_numpy(np.sin(2.0 * np.pi * (doys - 1.0) / 365.0).astype(np.float32))
        sample["target_doy_cos"] = torch.from_numpy(np.cos(2.0 * np.pi * (doys - 1.0) / 365.0).astype(np.float32))
        sample["target_month_sin"] = torch.from_numpy(np.sin(2.0 * np.pi * (months - 1.0) / 12.0).astype(np.float32))
        sample["target_month_cos"] = torch.from_numpy(np.cos(2.0 * np.pi * (months - 1.0) / 12.0).astype(np.float32))
        sample["lead_norm"] = torch.from_numpy(lead_norm)
        if self.future_forcing_channels or self.future_wind_proxy_channels:
            future_parts = [
                self._read_channel(name, start + self.input_len, self.pred_len)
                for name in self.future_forcing_channels
            ]
            if self.future_wind_proxy_channels:
                future_parts.extend(self._future_wind_proxy_parts(start + self.input_len, self.pred_len))
            future = np.stack(future_parts, axis=1)
            future = np.nan_to_num(future, nan=0.0, posinf=0.0, neginf=0.0)
            sample["future_forcing"] = torch.from_numpy(future.astype(np.float32))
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

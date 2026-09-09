from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import xarray as xr


TIME_CANDIDATES = ("time", "valid_time", "date")
LAT_CANDIDATES = ("lat", "latitude")
LON_CANDIDATES = ("lon", "longitude")


def _find_name(ds: xr.Dataset, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        if name in ds.coords or name in ds.variables:
            return name
    return None


def _normalized_dates(values: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(np.asarray(values).reshape(-1))).normalize()


def _accepted_celsius_units(units: str) -> bool:
    return units.strip().lower() in {
        "c",
        "degc",
        "celsius",
        "degree_celsius",
        "degrees_celsius",
    }


@dataclass(frozen=True)
class YearShard:
    path: Path
    dates: pd.DatetimeIndex
    time_name: str
    lat_name: str
    lon_name: str
    reverse_latitude: bool


@dataclass(frozen=True)
class DayLocation:
    shard_index: int
    local_index: int


class OISSTYearlyCatalog:
    """Validated date index over yearly regional OISST NetCDF files.

    NetCDF handles are never kept open. SST arrays are loaded on demand and
    retained in a small LRU cache, which is safe to copy into DataLoader workers.
    """

    def __init__(
        self,
        region_dir: str | Path,
        file_pattern: str,
        data_start: str,
        data_end: str,
        sst_var: str = "sst",
        mask_var: str = "ocean_mask",
        cache_size: int = 2,
    ) -> None:
        self.region_dir = Path(region_dir).expanduser().resolve()
        self.file_pattern = str(file_pattern)
        self.data_start = pd.Timestamp(data_start).normalize()
        self.data_end = pd.Timestamp(data_end).normalize()
        self.sst_var = str(sst_var)
        self.mask_var = str(mask_var)
        self.cache_size = int(cache_size)
        if self.data_end < self.data_start:
            raise ValueError("data_end must be on or after data_start")
        if self.cache_size < 1:
            raise ValueError("cache_size must be >= 1")
        if not self.region_dir.is_dir():
            raise FileNotFoundError(f"OISST region directory does not exist: {self.region_dir}")

        paths = sorted(self.region_dir.glob(self.file_pattern))
        if not paths:
            raise FileNotFoundError(
                f"No files matching {self.file_pattern!r} under {self.region_dir}"
            )

        self.shards: List[YearShard] = []
        self.lat: Optional[np.ndarray] = None
        self.lon: Optional[np.ndarray] = None
        self.ocean_mask: Optional[np.ndarray] = None
        self.units: Optional[str] = None
        date_locations: Dict[pd.Timestamp, DayLocation] = {}

        for path in paths:
            shard = self._inspect_shard(path)
            shard_index = len(self.shards)
            self.shards.append(shard)
            for local_index, date in enumerate(shard.dates):
                timestamp = pd.Timestamp(date)
                if timestamp < self.data_start or timestamp > self.data_end:
                    continue
                if timestamp in date_locations:
                    previous = self.shards[date_locations[timestamp].shard_index].path
                    raise ValueError(
                        f"Duplicate OISST date {timestamp.date()} in {previous} and {path}"
                    )
                date_locations[timestamp] = DayLocation(shard_index, local_index)

        expected_dates = pd.date_range(self.data_start, self.data_end, freq="D")
        missing = [date for date in expected_dates if date not in date_locations]
        if missing:
            preview = ", ".join(str(date.date()) for date in missing[:20])
            raise ValueError(
                f"OISST catalog is missing {len(missing)} dates in the selected period. "
                f"First missing dates: {preview}"
            )
        extra_selected = sorted(set(date_locations) - set(expected_dates))
        if extra_selected:
            raise ValueError(f"Internal catalog error: unexpected selected dates {extra_selected[:20]}")

        self.dates = expected_dates
        self.locations = [date_locations[pd.Timestamp(date)] for date in self.dates]
        if self.lat is None or self.lon is None or self.ocean_mask is None:
            raise ValueError("No valid OISST grid and mask were found")
        self.height = int(self.lat.size)
        self.width = int(self.lon.size)
        self._array_cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def _inspect_shard(self, path: Path) -> YearShard:
        with xr.open_dataset(path, decode_times=True, mask_and_scale=True, cache=False) as ds:
            time_name = _find_name(ds, TIME_CANDIDATES)
            lat_name = _find_name(ds, LAT_CANDIDATES)
            lon_name = _find_name(ds, LON_CANDIDATES)
            if time_name is None or lat_name is None or lon_name is None:
                raise KeyError(
                    f"Missing time/latitude/longitude coordinates in {path}; "
                    f"available={list(ds.variables)}"
                )
            if self.sst_var not in ds.data_vars:
                raise KeyError(f"SST variable {self.sst_var!r} is missing from {path}")
            if self.mask_var not in ds.data_vars:
                raise KeyError(f"Mask variable {self.mask_var!r} is missing from {path}")

            da = ds[self.sst_var]
            if da.dims != (time_name, lat_name, lon_name):
                raise ValueError(
                    f"SST dims in {path} are {da.dims}; expected "
                    f"({time_name!r}, {lat_name!r}, {lon_name!r})"
                )
            dates = _normalized_dates(ds[time_name].values)
            if dates.has_duplicates:
                duplicates = dates[dates.duplicated()].unique()
                raise ValueError(f"Duplicate dates within {path}: {list(duplicates[:20])}")
            if not dates.is_monotonic_increasing:
                raise ValueError(f"Time coordinate is not increasing in {path}")
            if len(dates) > 1 and not np.all(np.diff(dates.view("int64")) == 24 * 3600 * 10**9):
                raise ValueError(f"Time coordinate is not daily-continuous in {path}")

            lat_raw = np.asarray(ds[lat_name].values, dtype=np.float64).reshape(-1)
            lon = np.asarray(ds[lon_name].values, dtype=np.float64).reshape(-1)
            if lat_raw.size < 2 or lon.size < 2:
                raise ValueError(f"Latitude/longitude grid is too small in {path}")
            reverse_latitude = bool(lat_raw[0] > lat_raw[-1])
            lat = lat_raw[::-1] if reverse_latitude else lat_raw
            if not np.all(np.diff(lat) > 0) or not np.all(np.diff(lon) > 0):
                raise ValueError(f"Latitude and longitude must be strictly increasing in {path}")

            mask = np.asarray(ds[self.mask_var].values)
            if mask.shape != (lat_raw.size, lon.size):
                raise ValueError(
                    f"Mask shape in {path} is {mask.shape}; expected {(lat_raw.size, lon.size)}"
                )
            if reverse_latitude:
                mask = mask[::-1, :]
            mask = mask > 0

            units = str(da.attrs.get("units", ""))
            if not _accepted_celsius_units(units):
                raise ValueError(f"Unexpected SST units in {path}: {units!r}")
            if self.lat is None:
                self.lat = lat.astype(np.float32)
                self.lon = lon.astype(np.float32)
                self.ocean_mask = mask.astype(bool)
                self.units = units
            else:
                assert self.lon is not None
                assert self.ocean_mask is not None
                if lat.shape != self.lat.shape or not np.allclose(lat, self.lat, atol=1e-6, rtol=0.0):
                    raise ValueError(f"Latitude grid differs from the first yearly file: {path}")
                if lon.shape != self.lon.shape or not np.allclose(lon, self.lon, atol=1e-6, rtol=0.0):
                    raise ValueError(f"Longitude grid differs from the first yearly file: {path}")
                if not np.array_equal(mask, self.ocean_mask):
                    raise ValueError(f"Ocean mask differs from the first yearly file: {path}")
                if units != self.units:
                    raise ValueError(
                        f"SST units differ from the first yearly file: {path} has {units!r}, "
                        f"expected {self.units!r}"
                    )

            return YearShard(
                path=path,
                dates=dates,
                time_name=time_name,
                lat_name=lat_name,
                lon_name=lon_name,
                reverse_latitude=reverse_latitude,
            )

    def _load_shard(self, shard_index: int) -> np.ndarray:
        if shard_index in self._array_cache:
            values = self._array_cache.pop(shard_index)
            self._array_cache[shard_index] = values
            return values

        shard = self.shards[shard_index]
        with xr.open_dataset(
            shard.path,
            decode_times=False,
            mask_and_scale=True,
            cache=False,
        ) as ds:
            da = ds[self.sst_var].transpose(shard.time_name, shard.lat_name, shard.lon_name)
            values = np.asarray(da.load().values, dtype=np.float32)
        if shard.reverse_latitude:
            values = values[:, ::-1, :]
        expected_shape = (len(shard.dates), self.height, self.width)
        if values.shape != expected_shape:
            raise ValueError(
                f"Loaded SST shape from {shard.path} is {values.shape}; expected {expected_shape}"
            )
        finite_mask = np.isfinite(values)
        assert self.ocean_mask is not None
        if not np.all(finite_mask == self.ocean_mask[None, :, :]):
            raise ValueError(f"Finite SST mask changes or differs from ocean_mask in {shard.path}")

        self._array_cache[shard_index] = values
        while len(self._array_cache) > self.cache_size:
            self._array_cache.popitem(last=False)
        return values

    def load_window(self, start_position: int, length: int) -> np.ndarray:
        if start_position < 0 or length < 1 or start_position + length > len(self.dates):
            raise IndexError(
                f"Invalid OISST window start={start_position}, length={length}, days={len(self.dates)}"
            )
        output = np.empty((length, self.height, self.width), dtype=np.float32)
        output_position = 0
        global_position = start_position
        stop_position = start_position + length
        while global_position < stop_position:
            location = self.locations[global_position]
            shard_index = location.shard_index
            local_start = location.local_index
            run_length = 1
            while global_position + run_length < stop_position:
                candidate = self.locations[global_position + run_length]
                if (
                    candidate.shard_index != shard_index
                    or candidate.local_index != local_start + run_length
                ):
                    break
                run_length += 1
            values = self._load_shard(shard_index)
            output[output_position : output_position + run_length] = values[
                local_start : local_start + run_length
            ]
            output_position += run_length
            global_position += run_length
        return output

    def clear_cache(self) -> None:
        self._array_cache.clear()

    def summary(self) -> Dict[str, Any]:
        assert self.lat is not None
        assert self.lon is not None
        assert self.ocean_mask is not None
        selected_shards = {
            location.shard_index for location in self.locations
        }
        return {
            "region_dir": str(self.region_dir),
            "file_pattern": self.file_pattern,
            "selected_shards": int(len(selected_shards)),
            "available_shards": int(len(self.shards)),
            "date_start": str(self.dates[0].date()),
            "date_end": str(self.dates[-1].date()),
            "days": int(len(self.dates)),
            "shape": [self.height, self.width],
            "lat_first": float(self.lat[0]),
            "lat_last": float(self.lat[-1]),
            "lon_first": float(self.lon[0]),
            "lon_last": float(self.lon[-1]),
            "ocean_pixels": int(self.ocean_mask.sum()),
            "ocean_fraction": float(self.ocean_mask.mean()),
            "units": self.units,
        }


class OISSTSSTSequenceDataset(Dataset):
    """SST-only sequence samples for direct and TS-Conversion forecasting."""

    def __init__(
        self,
        catalog: OISSTYearlyCatalog,
        split: str,
        split_start: str,
        split_end: str,
        history_frames: int = 8,
        pred_len: int = 7,
        stride: int = 1,
        invalid_fill_value: float = 0.0,
        region: str = "unknown",
    ) -> None:
        self.catalog = catalog
        self.split = str(split)
        self.split_start = pd.Timestamp(split_start).normalize()
        self.split_end = pd.Timestamp(split_end).normalize()
        self.history_frames = int(history_frames)
        self.pred_len = int(pred_len)
        self.stride = int(stride)
        self.invalid_fill_value = float(invalid_fill_value)
        self.region = str(region)
        if self.history_frames < 2:
            raise ValueError("history_frames must be >= 2 to calculate SST changes")
        if self.pred_len < 1:
            raise ValueError("pred_len must be >= 1")
        if self.stride < 1:
            raise ValueError("stride must be >= 1")
        if self.split_end < self.split_start:
            raise ValueError(f"{self.split} split_end must be on or after split_start")
        if self.split_start < catalog.data_start or self.split_end > catalog.data_end:
            raise ValueError(
                f"{self.split} split {self.split_start.date()}..{self.split_end.date()} "
                f"is outside catalog {catalog.data_start.date()}..{catalog.data_end.date()}"
            )

        total_frames = self.history_frames + self.pred_len
        first_position = int(catalog.dates.searchsorted(self.split_start, side="left"))
        last_allowed_date = self.split_end - pd.Timedelta(days=total_frames - 1)
        last_position = int(catalog.dates.searchsorted(last_allowed_date, side="right")) - 1
        if last_position < first_position:
            raise ValueError(
                f"{self.split} period is too short for history_frames={self.history_frames} "
                f"and pred_len={self.pred_len}"
            )
        self.start_positions = list(range(first_position, last_position + 1, self.stride))
        if not self.start_positions:
            raise ValueError(f"No samples were generated for split={self.split}")

    def __len__(self) -> int:
        return len(self.start_positions)

    def sample_dates(self, index: int) -> Dict[str, List[str]]:
        start_position = self.start_positions[index]
        history = self.catalog.dates[
            start_position : start_position + self.history_frames
        ]
        future = self.catalog.dates[
            start_position + self.history_frames :
            start_position + self.history_frames + self.pred_len
        ]
        return {
            "history_dates": [str(date.date()) for date in history],
            "future_dates": [str(date.date()) for date in future],
        }

    def __getitem__(self, index: int) -> Dict[str, Any]:
        start_position = self.start_positions[index]
        total_frames = self.history_frames + self.pred_len
        window = self.catalog.load_window(start_position, total_frames)
        history = window[: self.history_frames]
        future = window[self.history_frames :]
        history_delta = np.diff(history, axis=0)
        future_with_anchor = np.concatenate([history[-1:], future], axis=0)
        future_delta = np.diff(future_with_anchor, axis=0)

        assert self.catalog.ocean_mask is not None
        mask = self.catalog.ocean_mask
        history = np.where(mask[None, :, :], history, self.invalid_fill_value)
        future = np.where(mask[None, :, :], future, self.invalid_fill_value)
        history_delta = np.where(mask[None, :, :], history_delta, 0.0)
        future_delta = np.where(mask[None, :, :], future_delta, 0.0)
        dates = self.sample_dates(index)
        return {
            "sst_history": torch.from_numpy(history[:, None, :, :].astype(np.float32)),
            "sst_delta_history": torch.from_numpy(
                history_delta[:, None, :, :].astype(np.float32)
            ),
            "sst_future": torch.from_numpy(future[:, None, :, :].astype(np.float32)),
            "sst_delta_future": torch.from_numpy(
                future_delta[:, None, :, :].astype(np.float32)
            ),
            "ocean_mask": torch.from_numpy(mask[None, :, :].astype(np.float32)),
            "history_dates": dates["history_dates"],
            "future_dates": dates["future_dates"],
            "sample_start_position": torch.tensor(start_position, dtype=torch.int64),
            "split": self.split,
            "region": self.region,
        }

    def summary(self) -> Dict[str, Any]:
        first_dates = self.sample_dates(0)
        last_dates = self.sample_dates(len(self) - 1)
        return {
            "split": self.split,
            "configured_start": str(self.split_start.date()),
            "configured_end": str(self.split_end.date()),
            "history_frames": self.history_frames,
            "history_delta_frames": self.history_frames - 1,
            "pred_len": self.pred_len,
            "stride": self.stride,
            "samples": len(self),
            "first_history_start": first_dates["history_dates"][0],
            "first_future_end": first_dates["future_dates"][-1],
            "last_history_start": last_dates["history_dates"][0],
            "last_future_end": last_dates["future_dates"][-1],
        }


def build_catalog_from_config(data_cfg: Dict[str, Any]) -> OISSTYearlyCatalog:
    return OISSTYearlyCatalog(
        region_dir=data_cfg["region_dir"],
        file_pattern=data_cfg.get("file_pattern", "*.nc"),
        data_start=data_cfg["data_start"],
        data_end=data_cfg["data_end"],
        sst_var=data_cfg.get("sst_var", "sst"),
        mask_var=data_cfg.get("mask_var", "ocean_mask"),
        cache_size=int(data_cfg.get("cache_size", 2)),
    )


def build_datasets_from_config(
    data_cfg: Dict[str, Any],
    catalog: Optional[OISSTYearlyCatalog] = None,
) -> Tuple[OISSTYearlyCatalog, Dict[str, OISSTSSTSequenceDataset]]:
    catalog = catalog or build_catalog_from_config(data_cfg)
    splits_cfg = data_cfg.get("splits")
    if not isinstance(splits_cfg, dict) or not splits_cfg:
        raise ValueError("data.splits must be a non-empty mapping")
    datasets: Dict[str, OISSTSSTSequenceDataset] = {}
    for split, split_cfg in splits_cfg.items():
        if not isinstance(split_cfg, dict):
            raise ValueError(f"data.splits.{split} must be a mapping")
        if "start" not in split_cfg or "end" not in split_cfg:
            raise KeyError(f"data.splits.{split} must contain start and end")
        datasets[split] = OISSTSSTSequenceDataset(
            catalog=catalog,
            split=split,
            split_start=split_cfg["start"],
            split_end=split_cfg["end"],
            history_frames=int(data_cfg.get("history_frames", 8)),
            pred_len=int(data_cfg.get("pred_len", 7)),
            stride=int(split_cfg.get("stride", data_cfg.get("stride", 1))),
            invalid_fill_value=float(data_cfg.get("invalid_fill_value", 0.0)),
            region=str(data_cfg.get("region", "unknown")),
        )
    return catalog, datasets

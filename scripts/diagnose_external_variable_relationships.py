import argparse
import copy
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import NetCDFSequenceDataset, _first_existing_var, _lat_coord, _lon_coord, _time_coord  # noqa: E402
from src.stv.utils import ensure_dir, load_config  # noqa: E402


EVENT_TYPES = ("all", "strong_abs", "strong_warming", "strong_cooling")


@dataclass
class ExternalField:
    name: str
    path: str
    var: str
    values: np.ndarray
    times: pd.DatetimeIndex
    date_to_index: Dict[pd.Timestamp, int]
    units: str


class CorrAcc:
    def __init__(self) -> None:
        self.count = 0.0
        self.sum_x = 0.0
        self.sum_y = 0.0
        self.sum_abs_y = 0.0
        self.sum_x2 = 0.0
        self.sum_y2 = 0.0
        self.sum_abs_y2 = 0.0
        self.sum_xy = 0.0
        self.sum_x_abs_y = 0.0

    def update(self, x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> None:
        region = mask & np.isfinite(x) & np.isfinite(y)
        if not region.any():
            return
        xv = x[region].astype(np.float64)
        yv = y[region].astype(np.float64)
        ay = np.abs(yv)
        self.count += float(xv.size)
        self.sum_x += float(xv.sum())
        self.sum_y += float(yv.sum())
        self.sum_abs_y += float(ay.sum())
        self.sum_x2 += float(np.square(xv).sum())
        self.sum_y2 += float(np.square(yv).sum())
        self.sum_abs_y2 += float(np.square(ay).sum())
        self.sum_xy += float((xv * yv).sum())
        self.sum_x_abs_y += float((xv * ay).sum())

    @staticmethod
    def _corr(n: float, sx: float, sy: float, sx2: float, sy2: float, sxy: float) -> float:
        if n <= 1:
            return float("nan")
        cov = sxy - sx * sy / n
        vx = sx2 - sx * sx / n
        vy = sy2 - sy * sy / n
        denom = np.sqrt(max(vx, 0.0) * max(vy, 0.0))
        return float(cov / denom) if denom > 0 else float("nan")

    def finalize(self) -> Dict[str, float]:
        n = self.count
        return {
            "count": float(n),
            "proxy_mean": float(self.sum_x / n) if n else float("nan"),
            "tendency_mean": float(self.sum_y / n) if n else float("nan"),
            "abs_tendency_mean": float(self.sum_abs_y / n) if n else float("nan"),
            "pearson_corr_tendency": self._corr(n, self.sum_x, self.sum_y, self.sum_x2, self.sum_y2, self.sum_xy),
            "pearson_corr_abs_tendency": self._corr(
                n,
                self.sum_x,
                self.sum_abs_y,
                self.sum_x2,
                self.sum_abs_y2,
                self.sum_x_abs_y,
            ),
        }


def parse_int_list(text: str) -> List[int]:
    out = []
    for item in text.split(","):
        item = item.strip()
        if item:
            out.append(int(item))
    if not out:
        raise ValueError("Integer list cannot be empty.")
    return out


def parse_external_spec(spec: str) -> Tuple[str, str, Optional[str]]:
    if "=" in spec:
        name, rest = spec.split("=", 1)
        name = name.strip()
    else:
        name, rest = "", spec
    rest = rest.strip()
    path = rest
    var = None
    if ":" in rest:
        path, var = rest.rsplit(":", 1)
        if len(path) == 1 and path.isalpha():
            path, var = rest, None
    path = path.strip()
    var = var.strip() if var else None
    if not name:
        name = var or Path(path).stem
    return name, path, var


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    keys: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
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


def load_external_field(spec: str) -> ExternalField:
    name, path, var_name = parse_external_spec(spec)
    ds = xr.open_dataset(path)
    try:
        var = _first_existing_var(ds, [var_name] if var_name else [name, Path(path).stem])
        time_name = _time_coord(ds)
        lat_name = _lat_coord(ds)
        lon_name = _lon_coord(ds)
        if lat_name is None or lon_name is None:
            raise KeyError(f"{path} must provide latitude and longitude coordinates.")
        da = ds[var]
        if da.ndim != 3:
            raise ValueError(f"{path}:{var} must be 3D (time, lat, lon), got dims={da.dims}, shape={da.shape}.")
        arr = da.values.astype(np.float32)
        lat = np.asarray(ds[lat_name].values)
        if len(lat) > 1 and lat[0] > lat[-1]:
            arr = arr[:, ::-1, :]
        times = pd.DatetimeIndex(pd.to_datetime(ds[time_name].values)).normalize()
        if times.has_duplicates:
            raise ValueError(f"{path}:{var} has duplicate days. Merge with duplicate-policy first/mean before diagnostics.")
        return ExternalField(
            name=name,
            path=path,
            var=var,
            values=arr,
            times=times,
            date_to_index={pd.Timestamp(t): i for i, t in enumerate(times)},
            units=str(da.attrs.get("units", "")),
        )
    finally:
        ds.close()


def event_mask(event_type: str, valid: np.ndarray, tendency: np.ndarray, threshold: float) -> np.ndarray:
    if event_type == "all":
        return valid
    if event_type == "strong_abs":
        return valid & (np.abs(tendency) >= threshold)
    if event_type == "strong_warming":
        return valid & (tendency >= threshold)
    if event_type == "strong_cooling":
        return valid & (tendency <= -threshold)
    raise ValueError(f"Unknown event type: {event_type}")


def season_name(month: int) -> str:
    if month in {12, 1, 2}:
        return "DJF"
    if month in {3, 4, 5}:
        return "MAM"
    if month in {6, 7, 8}:
        return "JJA"
    return "SON"


def validate_external_grid(dataset: NetCDFSequenceDataset, fields: Sequence[ExternalField]) -> None:
    expected_shape = dataset._read_channel("sst", dataset.indices[0], 1)[0].shape
    for field in fields:
        if field.values.shape[-2:] != expected_shape:
            raise ValueError(
                f"Grid mismatch for {field.name}: external={field.values.shape[-2:]}, sst={expected_shape}. "
                "Use scripts/prepare_external_variable_collection.py with --reference-path."
            )


def rows_from_group(group: Dict[Tuple[Any, ...], CorrAcc], columns: Sequence[str]) -> List[Dict[str, Any]]:
    rows = []
    for key, acc in sorted(group.items(), key=lambda item: tuple(str(v) for v in item[0])):
        row = {column: value for column, value in zip(columns, key)}
        row.update(acc.finalize())
        rows.append(row)
    return rows


def top_rows(rows: Sequence[Dict[str, Any]], event_type: str, metric: str, limit: int) -> List[Dict[str, Any]]:
    filtered = [row for row in rows if row.get("event_type") == event_type and np.isfinite(float(row.get(metric, np.nan)))]
    filtered.sort(key=lambda row: abs(float(row[metric])), reverse=True)
    return filtered[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose historical external-variable relation to future SST tendency.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--external", action="append", required=True, help="External spec, e.g. t2m=/path/t2m.nc:t2m")
    parser.add_argument("--split", default="train")
    parser.add_argument("--leads", default="1,3,5,7")
    parser.add_argument("--lags", default="0,1,2,3,5,7,10,14")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--stride", type=int, default=1, help="Additional diagnostic stride over config split samples.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = copy.deepcopy(cfg["data"])
    data_cfg["use_sst_anomaly"] = False
    dataset = NetCDFSequenceDataset(data_cfg, args.split, ["sst"])
    fields = [load_external_field(spec) for spec in args.external]
    validate_external_grid(dataset, fields)

    leads = parse_int_list(args.leads)
    lags = parse_int_list(args.lags)
    pred_len = int(data_cfg["pred_len"])
    bad_leads = [lead for lead in leads if lead < 1 or lead > pred_len]
    if bad_leads:
        raise ValueError(f"lead days out of range 1..{pred_len}: {bad_leads}")

    indices = list(dataset.indices)
    if args.stride > 1:
        indices = indices[:: int(args.stride)]
    if args.max_samples is not None:
        indices = indices[: int(args.max_samples)]

    by_event: Dict[Tuple[Any, ...], CorrAcc] = {}
    by_month: Dict[Tuple[Any, ...], CorrAcc] = {}
    by_season: Dict[Tuple[Any, ...], CorrAcc] = {}

    for start in tqdm(indices, desc=f"diagnose external relationships {args.split}"):
        base_idx = int(start) + int(dataset.input_len) - 1
        base_date = pd.Timestamp(dataset.times[base_idx]).normalize()
        last = dataset._read_channel("sst", base_idx, 1)[0]
        target = dataset._read_channel("sst", base_idx + 1, pred_len)
        base_valid = np.isfinite(last)
        if dataset.ocean_mask is not None:
            base_valid = base_valid & (dataset.ocean_mask > 0)
        for lag in lags:
            lag_date = base_date - pd.Timedelta(days=int(lag))
            for field in fields:
                ext_idx = field.date_to_index.get(lag_date)
                if ext_idx is None:
                    continue
                proxy = field.values[int(ext_idx)]
                for lead in leads:
                    lead_idx = int(lead) - 1
                    target_date = base_date + pd.Timedelta(days=int(lead))
                    tendency = target[lead_idx] - last
                    valid = base_valid & np.isfinite(target[lead_idx]) & np.isfinite(proxy)
                    month = int(target_date.month)
                    for event_type in EVENT_TYPES:
                        mask = event_mask(event_type, valid, tendency, args.threshold)
                        key = (field.name, int(lead), int(lag), event_type)
                        by_event.setdefault(key, CorrAcc()).update(proxy, tendency, mask)
                        month_key = (field.name, int(lead), int(lag), event_type, month)
                        by_month.setdefault(month_key, CorrAcc()).update(proxy, tendency, mask)
                        season_key = (field.name, int(lead), int(lag), event_type, season_name(month))
                        by_season.setdefault(season_key, CorrAcc()).update(proxy, tendency, mask)

    out_dir = ensure_dir(args.output)
    event_rows = rows_from_group(by_event, ["external", "lead_day", "lag_days", "event_type"])
    month_rows = rows_from_group(by_month, ["external", "lead_day", "lag_days", "event_type", "month"])
    season_rows = rows_from_group(by_season, ["external", "lead_day", "lag_days", "event_type", "season"])
    write_csv(out_dir / "correlation_by_event.csv", event_rows)
    write_csv(out_dir / "correlation_by_month.csv", month_rows)
    write_csv(out_dir / "correlation_by_season.csv", season_rows)

    summary = {
        "config": args.config,
        "split": args.split,
        "samples": int(len(indices)),
        "leads": leads,
        "lags": lags,
        "threshold": float(args.threshold),
        "externals": [
            {"name": field.name, "path": field.path, "var": field.var, "units": field.units, "shape": list(field.values.shape)}
            for field in fields
        ],
        "top_abs_corr_by_event": {
            event_type: top_rows(event_rows, event_type, "pearson_corr_tendency", 10) for event_type in EVENT_TYPES
        },
        "top_abs_corr_abs_tendency_by_event": {
            event_type: top_rows(event_rows, event_type, "pearson_corr_abs_tendency", 10) for event_type in EVENT_TYPES
        },
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=json_default)

    print("\n========== EXTERNAL VARIABLE RELATIONSHIPS ==========")
    print(f"split: {args.split}, samples={len(indices)}, leads={leads}, lags={lags}")
    for event_type in ("strong_abs", "strong_warming", "strong_cooling"):
        best = summary["top_abs_corr_by_event"][event_type][:3]
        if not best:
            print(f"{event_type}: no valid rows")
            continue
        formatted = "; ".join(
            f"{row['external']} lead={row['lead_day']} lag={row['lag_days']} corr={row['pearson_corr_tendency']:.4f}"
            for row in best
        )
        print(f"{event_type}: {formatted}")
    print(f"output: {out_dir}")
    print("====================================================")


if __name__ == "__main__":
    main()

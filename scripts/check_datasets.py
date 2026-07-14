import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.utils import ensure_dir, load_config
#检查几个数据集的基本信息，经纬度时间是否对齐等


def json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (np.datetime64,)):
        return str(value)
    return value


def find_coord(ds: xr.Dataset, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        if name in ds.coords:
            return name
    return None


def find_var(ds: xr.Dataset, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        if name in ds.data_vars:
            return name
    return None


def coord_summary(ds: xr.Dataset, name: Optional[str]) -> Dict[str, Any]:
    if name is None:
        return {"name": None, "exists": False}
    values = ds[name].values
    out: Dict[str, Any] = {
        "name": name,
        "exists": True,
        "length": int(values.shape[0]) if values.ndim > 0 else 1,
        "dtype": str(values.dtype),
    }
    if values.ndim > 0 and len(values) > 0:
        out["first"] = json_safe(values[0])
        out["last"] = json_safe(values[-1])
        if np.issubdtype(values.dtype, np.number):
            diffs = np.diff(values.astype(np.float64))
            out["min"] = float(np.nanmin(values))
            out["max"] = float(np.nanmax(values))
            out["ascending"] = bool(values[0] < values[-1]) if len(values) > 1 else None
            out["mean_step"] = float(np.nanmean(diffs)) if diffs.size else None
            out["min_step"] = float(np.nanmin(diffs)) if diffs.size else None
            out["max_step"] = float(np.nanmax(diffs)) if diffs.size else None
        else:
            times = pd.to_datetime(values)
            out["start"] = str(times[0])
            out["end"] = str(times[-1])
            if len(times) > 1:
                diffs = np.diff(times.values).astype("timedelta64[s]").astype(np.int64)
                out["mean_step_seconds"] = float(np.mean(diffs))
                out["min_step_seconds"] = int(np.min(diffs))
                out["max_step_seconds"] = int(np.max(diffs))
    return out


def sample_indices(length: int, samples: int) -> List[int]:
    if length <= 0:
        return []
    if samples <= 0 or samples >= length:
        return list(range(length))
    return sorted(set(np.linspace(0, length - 1, samples, dtype=int).tolist()))


def variable_stats(
    ds: xr.Dataset,
    var_name: str,
    time_name: Optional[str],
    sample_count: int,
    full_stats: bool,
) -> Dict[str, Any]:
    da = ds[var_name]
    arr = da
    mode = "full" if full_stats else "sample"
    if not full_stats and time_name in da.dims:
        idx = sample_indices(int(da.sizes[time_name]), sample_count)
        arr = da.isel({time_name: idx})

    values = arr.values.astype(np.float64)
    finite = np.isfinite(values)
    total = int(values.size)
    finite_count = int(finite.sum())
    nan_count = int(np.isnan(values).sum())
    out: Dict[str, Any] = {
        "name": var_name,
        "dims": list(da.dims),
        "shape": [int(x) for x in da.shape],
        "dtype": str(da.dtype),
        "units": da.attrs.get("units"),
        "long_name": da.attrs.get("long_name"),
        "stat_mode": mode,
        "stat_total_values": total,
        "finite_count": finite_count,
        "nan_count": nan_count,
        "nan_ratio": float(nan_count / max(total, 1)),
    }
    if finite_count > 0:
        vals = values[finite]
        out.update(
            {
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "p01": float(np.percentile(vals, 1)),
                "p50": float(np.percentile(vals, 50)),
                "p99": float(np.percentile(vals, 99)),
            }
        )
    return out


def inspect_dataset(
    name: str,
    path: str,
    var_candidates: Sequence[str],
    sample_count: int,
    full_stats: bool,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "name": name,
        "path": path,
        "exists": Path(path).exists(),
        "warnings": [],
    }
    if not report["exists"]:
        report["warnings"].append("文件不存在")
        return report

    ds = xr.open_dataset(path)
    time_name = find_coord(ds, ["time", "valid_time"])
    lat_name = find_coord(ds, ["lat", "latitude"])
    lon_name = find_coord(ds, ["lon", "longitude"])
    report["dims"] = {key: int(value) for key, value in ds.sizes.items()}
    report["coords"] = {
        "time": coord_summary(ds, time_name),
        "lat": coord_summary(ds, lat_name),
        "lon": coord_summary(ds, lon_name),
    }
    report["data_vars"] = list(ds.data_vars)
    report["variables"] = {}

    for logical_name in var_candidates:
        var_name = find_var(ds, [logical_name])
        if var_name is None:
            report["warnings"].append(f"变量缺失: {logical_name}")
            continue
        report["variables"][logical_name] = variable_stats(ds, var_name, time_name, sample_count, full_stats)

    if time_name is None:
        report["warnings"].append("缺少 time/valid_time 坐标")
    if lat_name is None:
        report["warnings"].append("缺少 lat/latitude 坐标")
    if lon_name is None:
        report["warnings"].append("缺少 lon/longitude 坐标")

    if lat_name is not None:
        lat = ds[lat_name].values
        if len(lat) > 1 and lat[0] > lat[-1]:
            report["warnings"].append("纬度为降序，训练代码会自动翻转，但建议确认所有文件方向一致")
    return report


def compare_reports(reports: Dict[str, Dict[str, Any]]) -> List[str]:
    warnings: List[str] = []
    valid = {name: rep for name, rep in reports.items() if rep.get("exists")}
    if not valid:
        return ["没有可比较的数据集"]

    ref_name = next(iter(valid))
    ref = valid[ref_name]
    ref_time = ref["coords"]["time"]
    ref_lat = ref["coords"]["lat"]
    ref_lon = ref["coords"]["lon"]

    for name, rep in valid.items():
        if rep["coords"]["time"].get("length") != ref_time.get("length"):
            warnings.append(f"{name} 时间长度与 {ref_name} 不一致")
        if rep["coords"]["time"].get("start") != ref_time.get("start") or rep["coords"]["time"].get("end") != ref_time.get("end"):
            warnings.append(f"{name} 时间范围与 {ref_name} 不一致")
        if rep["coords"]["lat"].get("length") != ref_lat.get("length") or rep["coords"]["lon"].get("length") != ref_lon.get("length"):
            warnings.append(f"{name} 空间网格大小与 {ref_name} 不一致")
        if rep["coords"]["lat"].get("min") != ref_lat.get("min") or rep["coords"]["lat"].get("max") != ref_lat.get("max"):
            warnings.append(f"{name} 纬度范围与 {ref_name} 不一致")
        if rep["coords"]["lon"].get("min") != ref_lon.get("min") or rep["coords"]["lon"].get("max") != ref_lon.get("max"):
            warnings.append(f"{name} 经度范围与 {ref_name} 不一致")
    return warnings


def range_warnings(report: Dict[str, Any]) -> List[str]:
    warnings: List[str] = []
    for var, stats in report.get("variables", {}).items():
        vmin = stats.get("min")
        vmax = stats.get("max")
        nan_ratio = stats.get("nan_ratio", 0.0)
        if nan_ratio > 0.7:
            warnings.append(f"{report['name']}:{var} NaN 比例过高: {nan_ratio:.2%}")
        if var in {"sst", "ssta"} and vmin is not None and vmax is not None:
            if vmin < -5 or vmax > 40:
                warnings.append(f"{report['name']}:{var} SST 范围可疑: {vmin:.3f} 到 {vmax:.3f}")
        if var in {"u10", "v10"} and vmin is not None and vmax is not None:
            if vmin < -80 or vmax > 80:
                warnings.append(f"{report['name']}:{var} 风速分量范围可疑: {vmin:.3f} 到 {vmax:.3f}")
        if var == "sla" and vmin is not None and vmax is not None:
            if vmin < -5 or vmax > 5:
                warnings.append(f"{report['name']}:{var} SLA 范围可疑: {vmin:.3f} 到 {vmax:.3f}")
    return warnings


def print_dataset_summary(report: Dict[str, Any]) -> None:
    print(f"\n--- {report['name']} ---")
    print(f"path: {report['path']}")
    print(f"exists: {report['exists']}")
    if not report["exists"]:
        return
    print(f"dims: {report['dims']}")
    for key in ["time", "lat", "lon"]:
        coord = report["coords"][key]
        print(f"{key}: {coord}")
    for var, stats in report.get("variables", {}).items():
        print(
            f"{var}: shape={stats['shape']} nan={stats['nan_ratio']:.2%} "
            f"min={stats.get('min')} max={stats.get('max')} mean={stats.get('mean')} std={stats.get('std')}"
        )
    for warning in report.get("warnings", []):
        print(f"[WARN] {warning}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stvformer_dynamics.yaml")
    parser.add_argument("--sst-path", default=None)
    parser.add_argument("--wind-path", default=None)
    parser.add_argument("--sla-path", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--sample-count", type=int, default=16, help="Number of time slices used for default statistics.")
    parser.add_argument("--full-stats", action="store_true", help="Scan full arrays for statistics. Slower but stricter.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    var_cfg = data_cfg.get("variables", {})

    sst_path = args.sst_path or data_cfg["sst_path"]
    wind_path = args.wind_path or data_cfg["wind_path"]
    sla_path = args.sla_path or data_cfg["sla_path"]
    output_dir = ensure_dir(args.output or str(Path(cfg["output_dir"]) / "dataset_check"))

    datasets = {
        "sst": (sst_path, [var_cfg.get("sst", "sst")]),
        "wind": (wind_path, [var_cfg.get("u10", "u10"), var_cfg.get("v10", "v10")]),
        "sla": (sla_path, [var_cfg.get("sla", "sla")]),
    }

    reports: Dict[str, Dict[str, Any]] = {}
    for name, (path, vars_) in datasets.items():
        reports[name] = inspect_dataset(name, path, vars_, args.sample_count, args.full_stats)

    global_warnings = compare_reports(reports)
    for report in reports.values():
        report["warnings"].extend(range_warnings(report))

    summary = {
        "config": args.config,
        "stat_mode": "full" if args.full_stats else "sample",
        "sample_count": args.sample_count,
        "datasets": reports,
        "alignment_warnings": global_warnings,
    }

    report_path = output_dir / "dataset_check_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=json_safe)

    print("\n========== 数据集检查结果 ==========")
    for report in reports.values():
        print_dataset_summary(report)
    print("\n--- 对齐检查 ---")
    if global_warnings:
        for warning in global_warnings:
            print(f"[WARN] {warning}")
    else:
        print("SST/Wind/SLA 的时间、经纬度范围和网格大小未发现明显不一致。")

    all_warnings = global_warnings + [w for rep in reports.values() for w in rep.get("warnings", [])]
    print("\n--- 总结 ---")
    print(f"统计模式: {'全量扫描' if args.full_stats else f'抽样 {args.sample_count} 个时间片'}")
    print(f"报告路径: {report_path}")
    if all_warnings:
        print(f"发现 {len(all_warnings)} 条警告，建议优先检查上方 [WARN] 项。")
    else:
        print("未发现明显结构、对齐或数值范围问题。")
    print("====================================\n")


if __name__ == "__main__":
    main()

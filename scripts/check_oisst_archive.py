from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm


FILENAME_RE = re.compile(r"^oisst-avhrr-v02r01\.(\d{8})\.nc$", re.IGNORECASE)
LAT_CANDIDATES = ("lat", "latitude")
LON_CANDIDATES = ("lon", "longitude")
TIME_CANDIDATES = ("time", "date")


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    return str(value)


def find_name(ds: xr.Dataset, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        if name in ds.coords or name in ds.variables:
            return name
    return None


def add_issue(
    issues: List[Dict[str, str]],
    severity: str,
    code: str,
    message: str,
    date: Optional[str] = None,
    path: Optional[Path] = None,
) -> None:
    issues.append(
        {
            "severity": severity,
            "code": code,
            "date": date or "",
            "path": str(path) if path is not None else "",
            "message": message,
        }
    )


def coord_summary(values: np.ndarray) -> Dict[str, Any]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    diffs = np.diff(values)
    return {
        "size": int(values.size),
        "first": float(values[0]) if values.size else None,
        "last": float(values[-1]) if values.size else None,
        "min": float(np.nanmin(values)) if values.size else None,
        "max": float(np.nanmax(values)) if values.size else None,
        "mean_step": float(np.nanmean(diffs)) if diffs.size else None,
        "strictly_increasing": bool(np.all(diffs > 0)) if diffs.size else True,
    }


def global_grid_errors(lat: np.ndarray, lon: np.ndarray, atol: float) -> List[str]:
    errors: List[str] = []
    expected_lat = -89.875 + np.arange(720, dtype=np.float64) * 0.25
    expected_lon = 0.125 + np.arange(1440, dtype=np.float64) * 0.25
    if lat.shape != expected_lat.shape or not np.allclose(lat, expected_lat, atol=atol, rtol=0.0):
        errors.append(
            "latitude grid is not the expected 720-point OISST grid "
            "(-89.875 to 89.875 at 0.25 degree)"
        )
    if lon.shape != expected_lon.shape or not np.allclose(lon, expected_lon, atol=atol, rtol=0.0):
        errors.append(
            "longitude grid is not the expected 1440-point OISST grid "
            "(0.125 to 359.875 at 0.25 degree)"
        )
    return errors


def normalize_internal_dates(values: np.ndarray) -> List[str]:
    timestamps = pd.to_datetime(np.asarray(values).reshape(-1))
    return [str(pd.Timestamp(value).normalize().date()) for value in timestamps]


def field_2d(
    da: xr.DataArray,
    lat_name: str,
    lon_name: str,
) -> xr.DataArray:
    field = da.squeeze(drop=True)
    if set(field.dims) != {lat_name, lon_name} or field.ndim != 2:
        raise ValueError(
            f"SST cannot be reduced to a 2-D latitude/longitude field; "
            f"dims after squeeze={field.dims}"
        )
    return field.transpose(lat_name, lon_name)


def mask_digest(finite: np.ndarray) -> str:
    packed = np.packbits(np.asarray(finite, dtype=np.uint8), axis=None)
    return hashlib.sha256(packed.tobytes()).hexdigest()


def write_csv(path: Path, rows: Iterable[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def audit_file(
    path: Path,
    filename_date: str,
    sst_var: str,
    read_data: bool,
    value_min: float,
    value_max: float,
    expect_global_grid: bool,
    grid_atol: float,
    reference: Dict[str, Any],
    issues: List[Dict[str, str]],
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "date": filename_date,
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "status": "error",
        "data_checked": read_data,
        "internal_time": "",
        "time_match": False,
        "sst_var": sst_var,
        "dims": "",
        "shape": "",
        "units": "",
        "lat_name": "",
        "lat_size": "",
        "lat_first": "",
        "lat_last": "",
        "lon_name": "",
        "lon_size": "",
        "lon_first": "",
        "lon_last": "",
        "finite_count": "",
        "total_count": "",
        "finite_ratio": "",
        "sst_min": "",
        "sst_max": "",
        "sst_mean": "",
        "mask_sha256": "",
        "warnings": "",
        "error": "",
    }
    row_warnings: List[str] = []

    try:
        with xr.open_dataset(
            path,
            decode_times=True,
            mask_and_scale=True,
            cache=False,
        ) as ds:
            time_name = find_name(ds, TIME_CANDIDATES)
            lat_name = find_name(ds, LAT_CANDIDATES)
            lon_name = find_name(ds, LON_CANDIDATES)
            missing_names = [
                label
                for label, name in (
                    ("time coordinate", time_name),
                    ("latitude coordinate", lat_name),
                    ("longitude coordinate", lon_name),
                )
                if name is None
            ]
            if sst_var not in ds.data_vars:
                missing_names.append(f"SST variable {sst_var!r}")
            if missing_names:
                raise KeyError("missing " + ", ".join(missing_names))

            assert time_name is not None
            assert lat_name is not None
            assert lon_name is not None
            da = ds[sst_var]
            lat = np.asarray(ds[lat_name].values, dtype=np.float64).reshape(-1)
            lon = np.asarray(ds[lon_name].values, dtype=np.float64).reshape(-1)
            internal_dates = normalize_internal_dates(ds[time_name].values)
            row["internal_time"] = ";".join(internal_dates)
            row["time_match"] = internal_dates == [filename_date]
            row["dims"] = ",".join(da.dims)
            row["shape"] = "x".join(str(value) for value in da.shape)
            row["units"] = str(da.attrs.get("units", ""))
            row["lat_name"] = lat_name
            row["lon_name"] = lon_name
            lat_info = coord_summary(lat)
            lon_info = coord_summary(lon)
            row["lat_size"] = lat_info["size"]
            row["lat_first"] = lat_info["first"]
            row["lat_last"] = lat_info["last"]
            row["lon_size"] = lon_info["size"]
            row["lon_first"] = lon_info["first"]
            row["lon_last"] = lon_info["last"]

            if not row["time_match"]:
                add_issue(
                    issues,
                    "critical",
                    "internal_time_mismatch",
                    f"filename date is {filename_date}, internal dates are {internal_dates}",
                    filename_date,
                    path,
                )

            if not lat_info["strictly_increasing"] or not lon_info["strictly_increasing"]:
                add_issue(
                    issues,
                    "critical",
                    "coordinate_order",
                    "latitude and/or longitude is not strictly increasing",
                    filename_date,
                    path,
                )

            if expect_global_grid:
                for message in global_grid_errors(lat, lon, grid_atol):
                    add_issue(
                        issues,
                        "critical",
                        "global_grid_mismatch",
                        message,
                        filename_date,
                        path,
                    )

            signature = {
                "dims": tuple(da.dims),
                "shape": tuple(int(value) for value in da.shape),
                "lat_name": lat_name,
                "lon_name": lon_name,
                "lat": lat,
                "lon": lon,
            }
            if not reference:
                reference.update(signature)
            else:
                mismatches: List[str] = []
                for key in ("dims", "shape", "lat_name", "lon_name"):
                    if signature[key] != reference[key]:
                        mismatches.append(key)
                if lat.shape != reference["lat"].shape or not np.allclose(
                    lat, reference["lat"], atol=grid_atol, rtol=0.0
                ):
                    mismatches.append("latitude values")
                if lon.shape != reference["lon"].shape or not np.allclose(
                    lon, reference["lon"], atol=grid_atol, rtol=0.0
                ):
                    mismatches.append("longitude values")
                if mismatches:
                    add_issue(
                        issues,
                        "critical",
                        "structure_mismatch",
                        "differs from the first readable file: " + ", ".join(mismatches),
                        filename_date,
                        path,
                    )

            units_normalized = row["units"].strip().lower()
            accepted_units = {
                "c",
                "degc",
                "celsius",
                "degree_celsius",
                "degrees_celsius",
            }
            if units_normalized not in accepted_units:
                message = f"unexpected or missing SST units: {row['units']!r}"
                row_warnings.append(message)
                add_issue(issues, "warning", "unexpected_units", message, filename_date, path)

            if read_data:
                field = field_2d(da, lat_name, lon_name)
                values = np.asarray(field.load().values)
                finite = np.isfinite(values)
                finite_count = int(finite.sum())
                total_count = int(values.size)
                row["finite_count"] = finite_count
                row["total_count"] = total_count
                row["finite_ratio"] = finite_count / total_count if total_count else 0.0
                row["mask_sha256"] = mask_digest(finite)
                if finite_count == 0:
                    add_issue(
                        issues,
                        "critical",
                        "no_finite_sst",
                        "SST field contains no finite values",
                        filename_date,
                        path,
                    )
                else:
                    valid = values[finite].astype(np.float64, copy=False)
                    sst_min = float(valid.min())
                    sst_max = float(valid.max())
                    row["sst_min"] = sst_min
                    row["sst_max"] = sst_max
                    row["sst_mean"] = float(valid.mean())
                    if sst_min < value_min or sst_max > value_max:
                        add_issue(
                            issues,
                            "critical",
                            "sst_out_of_range",
                            f"finite SST range [{sst_min:.4f}, {sst_max:.4f}] is outside "
                            f"allowed [{value_min}, {value_max}] degC",
                            filename_date,
                            path,
                        )

            row["status"] = "ok"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        add_issue(
            issues,
            "critical",
            "unreadable_or_invalid_file",
            row["error"],
            filename_date,
            path,
        )

    row["warnings"] = "; ".join(row_warnings)
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit a NOAA OISST AVHRR v2.1 daily archive without modifying the source files."
        )
    )
    parser.add_argument("--root", required=True, help="Root directory containing year subdirectories.")
    parser.add_argument("--start-date", default="1982-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--sst-var", default="sst")
    parser.add_argument(
        "--mode",
        choices=("full", "sampled", "metadata"),
        default="full",
        help=(
            "full reads SST from every file; sampled reads every --sample-step files; "
            "metadata only checks that files open and their structure is consistent."
        ),
    )
    parser.add_argument(
        "--sample-step",
        type=int,
        default=30,
        help="In sampled mode, fully read every Nth file. The first and last files are always read.",
    )
    parser.add_argument("--value-min", type=float, default=-5.0)
    parser.add_argument("--value-max", type=float, default=45.0)
    parser.add_argument("--grid-atol", type=float, default=1e-6)
    parser.add_argument(
        "--skip-global-grid-check",
        action="store_true",
        help="Skip the exact 720 x 1440 global OISST coordinate check.",
    )
    parser.add_argument(
        "--output-dir",
        default="oisst_archive_audit",
        help="Directory for summary.json, files.csv, and issues.csv.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.sample_step < 1:
        raise ValueError("--sample-step must be >= 1.")
    start = pd.Timestamp(args.start_date).normalize()
    end = pd.Timestamp(args.end_date).normalize()
    if end < start:
        raise ValueError("--end-date must be on or after --start-date.")

    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"OISST root directory does not exist: {root}")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    expected = pd.date_range(start, end, freq="D")
    expected_dates = {str(value.date()) for value in expected}
    recognized: Dict[str, List[Path]] = defaultdict(list)
    invalid_nc: List[Path] = []
    for path in root.rglob("*.nc"):
        match = FILENAME_RE.match(path.name)
        if match is None:
            invalid_nc.append(path)
            continue
        raw_date = match.group(1)
        try:
            parsed = pd.to_datetime(raw_date, format="%Y%m%d", errors="raise")
        except ValueError:
            invalid_nc.append(path)
            continue
        recognized[str(parsed.date())].append(path)

    partial_files = sorted(root.rglob("*.part"))
    discovered_dates = set(recognized)
    missing_dates = sorted(expected_dates - discovered_dates)
    extra_dates = sorted(discovered_dates - expected_dates)
    duplicate_dates = {
        date: sorted(str(path) for path in paths)
        for date, paths in recognized.items()
        if len(paths) > 1
    }

    issues: List[Dict[str, str]] = []
    for date in missing_dates:
        add_issue(issues, "critical", "missing_date", "expected file is missing", date)
    for date, paths in duplicate_dates.items():
        add_issue(
            issues,
            "critical",
            "duplicate_date",
            f"multiple files found for one date: {paths}",
            date,
        )
    for date in extra_dates:
        for path in recognized[date]:
            add_issue(
                issues,
                "warning",
                "date_outside_requested_range",
                "recognized OISST file is outside the requested audit period",
                date,
                path,
            )
    for path in partial_files:
        add_issue(
            issues,
            "critical",
            "partial_file",
            "unfinished .part file remains in the archive",
            path=path,
        )
    for path in invalid_nc:
        add_issue(
            issues,
            "warning",
            "unrecognized_nc_filename",
            "NetCDF filename does not match oisst-avhrr-v02r01.YYYYMMDD.nc",
            path=path,
        )

    audit_targets: List[Tuple[str, Path]] = []
    for date in sorted(recognized):
        for path in sorted(recognized[date]):
            audit_targets.append((date, path))

    data_indices: set[int] = set()
    if args.mode == "full":
        data_indices = set(range(len(audit_targets)))
    elif args.mode == "sampled" and audit_targets:
        data_indices = set(range(0, len(audit_targets), args.sample_step))
        data_indices.add(0)
        data_indices.add(len(audit_targets) - 1)

    print("NOAA OISST archive audit")
    print(f"Root: {root}")
    print(f"Expected period: {start.date()} to {end.date()} | days={len(expected)}")
    print(f"Recognized files: {len(audit_targets)} | unique dates={len(recognized)}")
    print(f"Mode: {args.mode} | files with full SST read={len(data_indices)}")
    print(f"Output directory: {output_dir}")

    rows: List[Dict[str, Any]] = []
    reference: Dict[str, Any] = {}
    for index, (date, path) in enumerate(tqdm(audit_targets, desc="audit OISST files", unit="file")):
        rows.append(
            audit_file(
                path=path,
                filename_date=date,
                sst_var=args.sst_var,
                read_data=index in data_indices,
                value_min=args.value_min,
                value_max=args.value_max,
                expect_global_grid=not args.skip_global_grid_check,
                grid_atol=args.grid_atol,
                reference=reference,
                issues=issues,
            )
        )

    mask_counts = Counter(str(row["mask_sha256"]) for row in rows if row["mask_sha256"])
    if len(mask_counts) > 1:
        add_issue(
            issues,
            "warning",
            "mask_changed",
            f"found {len(mask_counts)} distinct finite-value masks among data-checked files",
        )

    status_counts = Counter(str(row["status"]) for row in rows)
    unit_counts = Counter(str(row["units"]) for row in rows if row["units"] != "")
    dims_counts = Counter(str(row["dims"]) for row in rows if row["dims"] != "")
    shape_counts = Counter(str(row["shape"]) for row in rows if row["shape"] != "")
    checked_rows = [row for row in rows if row["finite_count"] != ""]
    finite_ratios = [float(row["finite_ratio"]) for row in checked_rows]
    sst_mins = [float(row["sst_min"]) for row in checked_rows if row["sst_min"] != ""]
    sst_maxs = [float(row["sst_max"]) for row in checked_rows if row["sst_max"] != ""]
    severity_counts = Counter(issue["severity"] for issue in issues)
    code_counts = Counter(issue["code"] for issue in issues)

    reference_summary: Optional[Dict[str, Any]] = None
    if reference:
        reference_summary = {
            "dims": list(reference["dims"]),
            "shape": list(reference["shape"]),
            "lat_name": reference["lat_name"],
            "lon_name": reference["lon_name"],
            "latitude": coord_summary(reference["lat"]),
            "longitude": coord_summary(reference["lon"]),
        }

    summary = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "requested_period": {
            "start": str(start.date()),
            "end": str(end.date()),
            "expected_days": int(len(expected)),
        },
        "mode": args.mode,
        "sample_step": args.sample_step if args.mode == "sampled" else None,
        "discovery": {
            "recognized_files": int(len(audit_targets)),
            "recognized_unique_dates": int(len(recognized)),
            "missing_dates_count": int(len(missing_dates)),
            "missing_dates": missing_dates,
            "duplicate_dates_count": int(len(duplicate_dates)),
            "duplicate_dates": duplicate_dates,
            "extra_dates_count": int(len(extra_dates)),
            "extra_dates": extra_dates,
            "partial_files_count": int(len(partial_files)),
            "partial_files": [str(path) for path in partial_files],
            "unrecognized_nc_count": int(len(invalid_nc)),
            "unrecognized_nc_files": [str(path) for path in invalid_nc],
        },
        "file_audit": {
            "status_counts": dict(status_counts),
            "data_checked_files": int(len(checked_rows)),
            "unit_counts": dict(unit_counts),
            "dimension_counts": dict(dims_counts),
            "shape_counts": dict(shape_counts),
            "reference_structure": reference_summary,
            "distinct_mask_count": int(len(mask_counts)),
            "mask_counts": dict(mask_counts),
            "finite_ratio_min": min(finite_ratios) if finite_ratios else None,
            "finite_ratio_max": max(finite_ratios) if finite_ratios else None,
            "sst_min": min(sst_mins) if sst_mins else None,
            "sst_max": max(sst_maxs) if sst_maxs else None,
        },
        "issues": {
            "severity_counts": dict(severity_counts),
            "code_counts": dict(code_counts),
            "critical_count": int(severity_counts.get("critical", 0)),
            "warning_count": int(severity_counts.get("warning", 0)),
        },
        "passed": severity_counts.get("critical", 0) == 0,
    }

    file_fields = [
        "date",
        "path",
        "size_bytes",
        "status",
        "data_checked",
        "internal_time",
        "time_match",
        "sst_var",
        "dims",
        "shape",
        "units",
        "lat_name",
        "lat_size",
        "lat_first",
        "lat_last",
        "lon_name",
        "lon_size",
        "lon_first",
        "lon_last",
        "finite_count",
        "total_count",
        "finite_ratio",
        "sst_min",
        "sst_max",
        "sst_mean",
        "mask_sha256",
        "warnings",
        "error",
    ]
    issue_fields = ("severity", "code", "date", "path", "message")
    files_path = output_dir / "files.csv"
    issues_path = output_dir / "issues.csv"
    summary_path = output_dir / "summary.json"
    write_csv(files_path, rows, file_fields)
    write_csv(issues_path, issues, issue_fields)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, default=json_default)

    print("\n========== OISST ARCHIVE AUDIT ==========")
    print(f"passed: {summary['passed']}")
    print(
        "dates: "
        f"expected={len(expected)}, unique={len(recognized)}, "
        f"missing={len(missing_dates)}, duplicate={len(duplicate_dates)}, extra={len(extra_dates)}"
    )
    print(
        "files: "
        f"recognized={len(audit_targets)}, ok={status_counts.get('ok', 0)}, "
        f"error={status_counts.get('error', 0)}, partial={len(partial_files)}"
    )
    print(
        "issues: "
        f"critical={severity_counts.get('critical', 0)}, "
        f"warning={severity_counts.get('warning', 0)}"
    )
    if checked_rows:
        print(
            "SST: "
            f"data_checked={len(checked_rows)}, range=[{summary['file_audit']['sst_min']}, "
            f"{summary['file_audit']['sst_max']}], distinct_masks={len(mask_counts)}"
        )
    print(f"summary: {summary_path}")
    print(f"file manifest: {files_path}")
    print(f"issues: {issues_path}")
    print("=========================================\n")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

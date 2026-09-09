from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.diagnose_future_wind_mechanism import (  # noqa: E402
    EVENT_TYPES,
    PROXY_BINS,
    SEASON_BY_MONTH,
    bin_label,
    derivative_scales_km,
    direction_sector,
    event_region,
    finalize_acc,
    finalize_corr,
    init_acc,
    lat_lon_grids,
    load_checkpoint,
    normalized_coords,
    parse_mask_spec,
    region_label,
    restore_sst_for_metrics,
    update_acc,
    update_corr,
    write_csv,
)
from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names  # noqa: E402
from src.stv.engine import _batch_context  # noqa: E402
from src.stv.model_factory import build_model  # noqa: E402
from src.stv.utils import attach_runtime_channel_stats, default_device, ensure_dir, load_config  # noqa: E402


EXTRA_PROXY_BINS: Dict[str, List[float]] = {
    "sst_grad_abs_C_per_100km": [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0, float("inf")],
    "wind_grad_alignment": [float("-inf"), -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, float("inf")],
    "wind_down_gradient_speed": [float("-inf"), -15.0, -10.0, -6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0, 10.0, 15.0, float("inf")],
}
ATTRIBUTION_PROXY_BINS = {**PROXY_BINS, **EXTRA_PROXY_BINS}


@dataclass
class RunBundle:
    name: str
    cfg: Dict[str, Any]
    config_path: str
    checkpoint_path: str
    keep_leads: List[int]
    dataset: NetCDFSequenceDataset
    loader: DataLoader
    model: torch.nn.Module
    pred_len: int


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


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
    if "future_forcing" in context:
        future = context["future_forcing"].clone()
        future = future * future_mask_tensor(keep_leads, pred_len, future.device, future.dtype)
        context["future_forcing"] = future
    elif keep_leads:
        raise ValueError("A non-empty future mask requires batch['future_forcing'].")
    return context


def model_forward(bundle: RunBundle, batch: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    x = batch["x"].to(device, non_blocking=True)
    last_sst = batch["last_sst"].to(device, non_blocking=True)
    if bool(getattr(bundle.model, "uses_batch_context", False)):
        out = bundle.model(
            x,
            last_sst=last_sst,
            batch_context=masked_context(batch, device, bundle.keep_leads, bundle.pred_len),
        )
    else:
        out = bundle.model(x, last_sst=last_sst)
    return out["pred"] if isinstance(out, dict) else out


def build_bundle(
    *,
    name: str,
    config_path: str,
    checkpoint_path: str,
    mask_spec: str,
    split: str,
    device: torch.device,
    batch_size: int | None,
    num_workers: int | None,
) -> RunBundle:
    cfg = load_config(config_path)
    ckpt = load_checkpoint(checkpoint_path)
    channel_names = ckpt.get("channel_names", build_channel_names(cfg))
    stats = ChannelStats(
        mean=np.asarray(ckpt["stats_mean"], dtype=np.float32),
        std=np.asarray(ckpt["stats_std"], dtype=np.float32),
    )
    attach_runtime_channel_stats(cfg, channel_names, stats)
    pred_len = int(cfg["data"]["pred_len"])
    _, keep_leads = parse_mask_spec(mask_spec, pred_len)
    dataset = NetCDFSequenceDataset(cfg["data"], split, channel_names, stats=stats)
    workers = int(cfg["data"].get("num_workers", 0) if num_workers is None else num_workers)
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size or cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
    model = build_model(cfg, channel_names).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return RunBundle(
        name=name,
        cfg=cfg,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        keep_leads=keep_leads,
        dataset=dataset,
        loader=loader,
        model=model,
        pred_len=pred_len,
    )


def validate_alignment(bundles: Sequence[RunBundle]) -> None:
    ref = bundles[0]
    for bundle in bundles[1:]:
        if bundle.pred_len != ref.pred_len:
            raise ValueError(f"pred_len mismatch: {ref.name}={ref.pred_len}, {bundle.name}={bundle.pred_len}")
        if len(bundle.dataset) != len(ref.dataset):
            raise ValueError(f"Dataset length mismatch: {ref.name}={len(ref.dataset)}, {bundle.name}={len(bundle.dataset)}")
        if bundle.dataset.indices != ref.dataset.indices:
            raise ValueError(f"Dataset indices differ between {ref.name} and {bundle.name}; use aligned split/stride/date configs.")


def read_reference_future_wind(dataset: NetCDFSequenceDataset, starts: Sequence[int], pred_len: int) -> np.ndarray:
    if "u10" not in dataset.sources or "v10" not in dataset.sources:
        raise ValueError("Reference dataset must have access to u10/v10. Use a full future wind config as --base-config.")
    parts = []
    for start in starts:
        future_start = int(start) + int(dataset.input_len)
        u10 = dataset._read_channel("u10", future_start, pred_len)
        v10 = dataset._read_channel("v10", future_start, pred_len)
        parts.append(np.stack([u10, v10], axis=1))
    return np.stack(parts, axis=0).astype(np.float32)


def wind_and_sst_proxies(
    future_uv: np.ndarray,
    valid: np.ndarray,
    last_sst: np.ndarray,
    dx_by_row: np.ndarray,
    dy_km: float,
) -> Dict[str, np.ndarray]:
    u = future_uv[:, :, 0]
    v = future_uv[:, :, 1]
    speed = np.sqrt(u * u + v * v + 1e-6)
    stress = speed * speed
    lead_count = np.arange(1, speed.shape[1] + 1, dtype=np.float32)[None, :, None, None]
    cumulative_speed = np.cumsum(speed, axis=1) / lead_count
    cumulative_stress = np.cumsum(stress, axis=1) / lead_count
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

    sst = last_sst[:, 0]
    dsst_dy = np.gradient(sst, dy_km, axis=-2)
    dsst_dx = np.gradient(sst, axis=-1) / dx_by_row[None, :, :]
    grad_abs = np.sqrt(dsst_dx * dsst_dx + dsst_dy * dsst_dy + 1e-12)
    grad_abs_100km = grad_abs * 100.0
    grad_x = dsst_dx / np.maximum(grad_abs, 1e-6)
    grad_y = dsst_dy / np.maximum(grad_abs, 1e-6)
    wind_down_gradient_speed = u * grad_x[:, None] + v * grad_y[:, None]
    wind_grad_alignment = wind_down_gradient_speed / np.maximum(speed, 1e-6)

    grad_abs_seq = np.repeat(grad_abs_100km[:, None], speed.shape[1], axis=1)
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
        "sst_grad_abs_C_per_100km": grad_abs_seq,
        "wind_grad_alignment": wind_grad_alignment,
        "wind_down_gradient_speed": wind_down_gradient_speed,
    }


def update_proxy_bins(
    groups: Dict[Tuple[Any, ...], Dict[str, float]],
    pair: str,
    proxy_name: str,
    proxy_values: np.ndarray,
    edges: Sequence[float],
    event_type: str,
    event_mask: np.ndarray,
    lead_day: int,
    ref_err: np.ndarray,
    cand_err: np.ndarray,
    true_tendency: np.ndarray,
    ref_tendency: np.ndarray,
    cand_tendency: np.ndarray,
) -> None:
    selected = event_mask & np.isfinite(proxy_values)
    if not selected.any():
        return
    clipped = np.digitize(proxy_values[selected], np.asarray(edges[1:-1], dtype=np.float64), right=False)
    ref_selected = ref_err[selected]
    cand_selected = cand_err[selected]
    true_selected = true_tendency[selected]
    ref_tendency_selected = ref_tendency[selected]
    cand_tendency_selected = cand_tendency[selected]
    for idx in np.unique(clipped):
        bin_region = clipped == idx
        update_acc(
            groups[(pair, event_type, proxy_name, bin_label(edges, idx), lead_day)],
            ref_selected[bin_region],
            cand_selected[bin_region],
            true_selected[bin_region],
            ref_tendency_selected[bin_region],
            cand_tendency_selected[bin_region],
        )


def row_sort_key(row: Dict[str, Any], columns: Sequence[str]) -> Tuple[str, ...]:
    return tuple(str(row.get(col, "")) for col in columns)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare no/proxy/full wind runs and attribute where each step reduces SST forecast error. "
            "Use a full future-wind config as base/full reference so raw u10/v10 are available for bins."
        )
    )
    parser.add_argument("--base-config", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--base-mask", default="none")
    parser.add_argument("--proxy-config", required=True)
    parser.add_argument("--proxy-checkpoint", required=True)
    parser.add_argument("--proxy-mask", default="full")
    parser.add_argument("--full-config", required=True)
    parser.add_argument("--full-checkpoint", required=True)
    parser.add_argument("--full-mask", default="full")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--lat-bin-size", type=float, default=5.0)
    parser.add_argument("--lon-bin-size", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    device = default_device()
    base = build_bundle(
        name="none",
        config_path=args.base_config,
        checkpoint_path=args.base_checkpoint,
        mask_spec=args.base_mask,
        split=args.split,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    proxy = build_bundle(
        name="proxy",
        config_path=args.proxy_config,
        checkpoint_path=args.proxy_checkpoint,
        mask_spec=args.proxy_mask,
        split=args.split,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    full = build_bundle(
        name="full",
        config_path=args.full_config,
        checkpoint_path=args.full_checkpoint,
        mask_spec=args.full_mask,
        split=args.split,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    bundles = [base, proxy, full]
    validate_alignment(bundles)

    output_dir = ensure_dir(args.output)
    pred_len = base.pred_len
    lat, lon = normalized_coords(base.dataset)
    sample = base.dataset[0]["mask"]
    height, width = int(sample.shape[-2]), int(sample.shape[-1])
    lat_grid, lon_grid = lat_lon_grids(lat, lon, height, width)
    dx_by_row, dy_km = derivative_scales_km(lat, lon, height, width)

    groups: Dict[str, Dict[Tuple[Any, ...], Dict[str, float]]] = {
        "by_event": defaultdict(init_acc),
        "by_lead": defaultdict(init_acc),
        "by_month": defaultdict(init_acc),
        "by_season": defaultdict(init_acc),
        "by_region": defaultdict(init_acc),
        "by_proxy_lead_bin": defaultdict(init_acc),
        "by_direction": defaultdict(init_acc),
    }
    corr_groups: Dict[Tuple[Any, ...], Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    top_rows: List[Dict[str, Any]] = []

    pair_specs = [
        ("none_to_proxy", "none", "proxy"),
        ("proxy_to_full", "proxy", "full"),
        ("none_to_full", "none", "full"),
    ]

    with torch.no_grad():
        seen_samples = 0
        iterators = zip(base.loader, proxy.loader, full.loader)
        for batch_idx, batches in enumerate(tqdm(iterators, total=len(base.loader), desc=f"diagnose wind attribution {args.split}")):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            batch_by_name = {"none": batches[0], "proxy": batches[1], "full": batches[2]}
            batch_size = int(batches[0]["x"].shape[0])
            starts = [base.dataset.indices[seen_samples + offset] for offset in range(batch_size)]

            preds_metric: Dict[str, np.ndarray] = {}
            err_by_name: Dict[str, np.ndarray] = {}
            tendency_by_name: Dict[str, np.ndarray] = {}
            target_metric = None
            last_metric = None
            valid_np = batches[0]["mask"].detach().cpu().numpy() > 0
            for bundle in bundles:
                batch = batch_by_name[bundle.name]
                y = batch["y"].to(device, non_blocking=True)
                last_sst = batch["last_sst"].to(device, non_blocking=True)
                pred = model_forward(bundle, batch, device)
                pred_m, y_m, last_m = restore_sst_for_metrics(batch, pred, y, last_sst, device)
                pred_np = pred_m.detach().cpu().numpy()
                y_np = y_m.detach().cpu().numpy()
                last_np = last_m.detach().cpu().numpy()
                preds_metric[bundle.name] = pred_np
                err_by_name[bundle.name] = pred_np - y_np
                tendency_by_name[bundle.name] = pred_np - last_np[:, None]
                if target_metric is None:
                    target_metric = y_np
                    last_metric = last_np

            assert target_metric is not None and last_metric is not None
            true_tendency_np = target_metric - last_metric[:, None]
            future_uv = read_reference_future_wind(base.dataset, starts, pred_len)
            proxies = wind_and_sst_proxies(future_uv, valid_np, last_metric, dx_by_row, dy_km)

            for b in range(batch_size):
                dataset_idx = seen_samples + b
                start = int(base.dataset.indices[dataset_idx])
                init_date = pd.Timestamp(base.dataset.times[start + base.dataset.input_len - 1])
                for lead_idx in range(pred_len):
                    lead_day = int(lead_idx + 1)
                    target_date = pd.Timestamp(base.dataset.times[start + base.dataset.input_len + lead_idx])
                    month = int(target_date.month)
                    season = SEASON_BY_MONTH[month]
                    valid = valid_np[b, lead_idx, 0]
                    if not valid.any():
                        continue
                    true_tendency = true_tendency_np[b, lead_idx, 0]
                    direction = direction_sector(proxies["direction_deg"][b, lead_idx])

                    for pair_name, ref_name, cand_name in pair_specs:
                        ref_err = err_by_name[ref_name][b, lead_idx, 0]
                        cand_err = err_by_name[cand_name][b, lead_idx, 0]
                        ref_tendency = tendency_by_name[ref_name][b, lead_idx, 0]
                        cand_tendency = tendency_by_name[cand_name][b, lead_idx, 0]
                        reduction = np.square(ref_err) - np.square(cand_err)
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
                                groups["by_event"][(pair_name, event_type)],
                                ref_err[region],
                                cand_err[region],
                                true_tendency[region],
                                ref_tendency[region],
                                cand_tendency[region],
                            )
                            update_acc(
                                groups["by_lead"][(pair_name, event_type, lead_day)],
                                ref_err[region],
                                cand_err[region],
                                true_tendency[region],
                                ref_tendency[region],
                                cand_tendency[region],
                            )
                            update_acc(
                                groups["by_month"][(pair_name, event_type, month)],
                                ref_err[region],
                                cand_err[region],
                                true_tendency[region],
                                ref_tendency[region],
                                cand_tendency[region],
                            )
                            update_acc(
                                groups["by_season"][(pair_name, event_type, season)],
                                ref_err[region],
                                cand_err[region],
                                true_tendency[region],
                                ref_tendency[region],
                                cand_tendency[region],
                            )

                            for proxy_name, edges in ATTRIBUTION_PROXY_BINS.items():
                                if proxy_name == "direction_deg":
                                    continue
                                proxy_values = proxies[proxy_name][b, lead_idx]
                                update_proxy_bins(
                                    groups["by_proxy_lead_bin"],
                                    pair_name,
                                    proxy_name,
                                    proxy_values,
                                    edges,
                                    event_type,
                                    region,
                                    lead_day,
                                    ref_err,
                                    cand_err,
                                    true_tendency,
                                    ref_tendency,
                                    cand_tendency,
                                )
                                update_corr(
                                    corr_groups[(pair_name, event_type, proxy_name)],
                                    proxy_values[region],
                                    reduction[region],
                                )

                            direction_selected = direction[region]
                            ref_selected = ref_err[region]
                            cand_selected = cand_err[region]
                            true_selected = true_tendency[region]
                            ref_tendency_selected = ref_tendency[region]
                            cand_tendency_selected = cand_tendency[region]
                            for label in np.unique(direction_selected):
                                dir_region = direction_selected == label
                                update_acc(
                                    groups["by_direction"][(pair_name, event_type, str(label), lead_day)],
                                    ref_selected[dir_region],
                                    cand_selected[dir_region],
                                    true_selected[dir_region],
                                    ref_tendency_selected[dir_region],
                                    cand_tendency_selected[dir_region],
                                )

                            if event_type in {"strong_abs", "strong_warming", "strong_cooling"}:
                                ys, xs = np.where(region)
                                if ys.size:
                                    reg = region_label(
                                        float(np.mean(lat_grid[ys, xs])),
                                        float(np.mean(lon_grid[ys, xs])),
                                        float(args.lat_bin_size),
                                        float(args.lon_bin_size),
                                    )
                                    update_acc(
                                        groups["by_region"][(pair_name, event_type, reg)],
                                        ref_err[region],
                                        cand_err[region],
                                        true_tendency[region],
                                        ref_tendency[region],
                                        cand_tendency[region],
                                    )

                        if sample_strong_count > 0:
                            top_rows.append(
                                {
                                    "pair": pair_name,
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
        "by_event": ["pair", "event_type"],
        "by_lead": ["pair", "event_type", "lead_day"],
        "by_month": ["pair", "event_type", "month"],
        "by_season": ["pair", "event_type", "season"],
        "by_region": ["pair", "event_type", "region"],
        "by_proxy_lead_bin": ["pair", "event_type", "proxy", "bin", "lead_day"],
        "by_direction": ["pair", "event_type", "direction", "lead_day"],
    }

    finalized: Dict[str, List[Dict[str, Any]]] = {}
    output_files: Dict[str, str] = {}
    for group_name, accs in groups.items():
        rows = []
        for key, acc in accs.items():
            rows.append(finalize_acc(dict(zip(group_columns[group_name], key)), acc))
        rows.sort(key=lambda row: row_sort_key(row, group_columns[group_name]))
        finalized[group_name] = rows
        path = output_dir / f"{group_name}.csv"
        write_csv(path, rows)
        output_files[group_name] = str(path)

    corr_rows = []
    for key, acc in corr_groups.items():
        pair, event_type, proxy_name = key
        corr_rows.append(finalize_corr({"pair": pair, "event_type": event_type, "proxy": proxy_name}, acc))
    corr_rows.sort(key=lambda row: (str(row["pair"]), str(row["event_type"]), str(row["proxy"])))
    write_csv(output_dir / "proxy_correlations.csv", corr_rows)
    output_files["proxy_correlations"] = str(output_dir / "proxy_correlations.csv")

    for pair_name, _, _ in pair_specs:
        pair_rows = [row for row in top_rows if row["pair"] == pair_name]
        pair_rows.sort(key=lambda row: row["strong_abs_error_reduction_sse"], reverse=True)
        write_csv(output_dir / f"{pair_name}_top_strong_event_improvements.csv", pair_rows[: int(args.top_k)])
        write_csv(output_dir / f"{pair_name}_top_strong_event_degradations.csv", list(reversed(pair_rows[-int(args.top_k) :])))

    summary_rows = finalized["by_event"]
    write_csv(output_dir / "summary_by_event.csv", summary_rows)
    output_files["summary_by_event"] = str(output_dir / "summary_by_event.csv")

    report = {
        "split": args.split,
        "threshold_C": float(args.threshold),
        "runs": {
            "none": {"config": args.base_config, "checkpoint": args.base_checkpoint, "mask": args.base_mask},
            "proxy": {"config": args.proxy_config, "checkpoint": args.proxy_checkpoint, "mask": args.proxy_mask},
            "full": {"config": args.full_config, "checkpoint": args.full_checkpoint, "mask": args.full_mask},
        },
        "outputs": output_files,
        "summary_by_event": summary_rows,
        "proxy_correlations": corr_rows,
    }
    with open(output_dir / "wind_improvement_attribution.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=json_default)

    print("\n========== WIND IMPROVEMENT ATTRIBUTION ==========")
    for pair_name, _, _ in pair_specs:
        print(f"\n[{pair_name}]")
        for event_type in EVENT_TYPES:
            row = next((r for r in summary_rows if r["pair"] == pair_name and r["event_type"] == event_type), None)
            if row is None:
                continue
            print(
                f"{event_type}: ref={row['base_rmse_C']:.4f} cand={row['oracle_rmse_C']:.4f} "
                f"rel_reduction={row['relative_sse_reduction']:.3f} improved={row['improved_fraction']:.3f} "
                f"ref_amp={row['base_amp_ratio']:.3f} cand_amp={row['oracle_amp_ratio']:.3f}"
            )
    print(f"\noutput: {output_dir}")
    print("==================================================\n")


if __name__ == "__main__":
    main()

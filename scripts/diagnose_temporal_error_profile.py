from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names  # noqa: E402
from src.stv.engine import _batch_context  # noqa: E402
from src.stv.model_factory import build_model  # noqa: E402
from src.stv.utils import attach_runtime_channel_stats, default_device, ensure_dir, load_config  # noqa: E402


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
EVENT_TYPES = ("all", "strong_abs", "strong_warming", "strong_cooling")


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return str(value)
    return str(value)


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


def init_accumulator() -> Dict[str, float]:
    return {
        "count": 0.0,
        "sse": 0.0,
        "sae": 0.0,
        "bias_sum": 0.0,
        "true_tendency_sum": 0.0,
        "pred_tendency_sum": 0.0,
        "true_abs_tendency_sum": 0.0,
        "pred_abs_tendency_sum": 0.0,
        "same_sign_count": 0.0,
        "same_sign_under_amp_count": 0.0,
        "same_sign_over_amp_count": 0.0,
    }


def update_accumulator(
    acc: Dict[str, float],
    err_vals: np.ndarray,
    true_tendency_vals: np.ndarray,
    pred_tendency_vals: np.ndarray,
) -> None:
    if err_vals.size == 0:
        return
    err_vals = np.asarray(err_vals, dtype=np.float64)
    true_vals = np.asarray(true_tendency_vals, dtype=np.float64)
    pred_vals = np.asarray(pred_tendency_vals, dtype=np.float64)
    true_abs = np.abs(true_vals)
    pred_abs = np.abs(pred_vals)
    same_sign = np.sign(true_vals) == np.sign(pred_vals)
    under_amp = same_sign & (pred_abs < true_abs)
    over_amp = same_sign & (pred_abs > true_abs)

    acc["count"] += float(err_vals.size)
    acc["sse"] += float(np.square(err_vals).sum())
    acc["sae"] += float(np.abs(err_vals).sum())
    acc["bias_sum"] += float(err_vals.sum())
    acc["true_tendency_sum"] += float(true_vals.sum())
    acc["pred_tendency_sum"] += float(pred_vals.sum())
    acc["true_abs_tendency_sum"] += float(true_abs.sum())
    acc["pred_abs_tendency_sum"] += float(pred_abs.sum())
    acc["same_sign_count"] += float(same_sign.sum())
    acc["same_sign_under_amp_count"] += float(under_amp.sum())
    acc["same_sign_over_amp_count"] += float(over_amp.sum())


def finalize_row(keys: Dict[str, Any], acc: Dict[str, float], total_sse: float) -> Dict[str, Any]:
    count = float(acc["count"])
    sse = float(acc["sse"])
    true_abs = float(acc["true_abs_tendency_sum"])
    pred_abs = float(acc["pred_abs_tendency_sum"])
    same_sign = float(acc["same_sign_count"])
    return {
        **keys,
        "count": count,
        "sse": sse,
        "sse_fraction": sse / total_sse if total_sse > 0 else float("nan"),
        "rmse_C": math.sqrt(sse / count) if count > 0 else float("nan"),
        "mae_C": float(acc["sae"]) / count if count > 0 else float("nan"),
        "bias_C": float(acc["bias_sum"]) / count if count > 0 else float("nan"),
        "mean_true_tendency_C": float(acc["true_tendency_sum"]) / count if count > 0 else float("nan"),
        "mean_pred_tendency_C": float(acc["pred_tendency_sum"]) / count if count > 0 else float("nan"),
        "mean_true_abs_tendency_C": true_abs / count if count > 0 else float("nan"),
        "mean_pred_abs_tendency_C": pred_abs / count if count > 0 else float("nan"),
        "pred_true_abs_tendency_ratio": pred_abs / true_abs if true_abs > 0 else float("nan"),
        "same_sign_ratio": same_sign / count if count > 0 else float("nan"),
        "same_sign_under_amp_ratio": float(acc["same_sign_under_amp_count"]) / same_sign if same_sign > 0 else float("nan"),
        "same_sign_over_amp_ratio": float(acc["same_sign_over_amp_count"]) / same_sign if same_sign > 0 else float("nan"),
    }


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


def event_mask(event_type: str, valid: np.ndarray, true_tendency: np.ndarray, threshold: float) -> np.ndarray:
    if event_type == "all":
        return valid
    if event_type == "strong_abs":
        return valid & (np.abs(true_tendency) >= threshold)
    if event_type == "strong_warming":
        return valid & (true_tendency >= threshold)
    if event_type == "strong_cooling":
        return valid & (true_tendency <= -threshold)
    raise ValueError(f"Unknown event_type={event_type}.")


def safe_metric(err_vals: np.ndarray, true_vals: np.ndarray, pred_vals: np.ndarray) -> Dict[str, float]:
    if err_vals.size == 0:
        return {
            "count": 0.0,
            "rmse_C": float("nan"),
            "mae_C": float("nan"),
            "sse": 0.0,
            "pred_true_abs_tendency_ratio": float("nan"),
            "same_sign_ratio": float("nan"),
            "under_amp_ratio": float("nan"),
        }
    true_abs = np.abs(true_vals)
    pred_abs = np.abs(pred_vals)
    same_sign = np.sign(true_vals) == np.sign(pred_vals)
    under_amp = same_sign & (pred_abs < true_abs)
    sse = float(np.square(err_vals).sum())
    return {
        "count": float(err_vals.size),
        "rmse_C": math.sqrt(sse / float(err_vals.size)),
        "mae_C": float(np.abs(err_vals).mean()),
        "sse": sse,
        "pred_true_abs_tendency_ratio": float(pred_abs.sum() / true_abs.sum()) if true_abs.sum() > 0 else float("nan"),
        "same_sign_ratio": float(same_sign.mean()),
        "under_amp_ratio": float(under_amp.sum() / same_sign.sum()) if same_sign.sum() > 0 else float("nan"),
    }


def save_curve(path: Path, rows: List[Dict[str, Any]], x_key: str, y_key: str, title: str, ylabel: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda row: row[x_key])
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot([row[x_key] for row in rows], [row[y_key] for row in rows], marker="o", linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel(x_key)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_event_lead_curve(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for event_type in EVENT_TYPES:
        subset = sorted([row for row in rows if row["event_type"] == event_type], key=lambda row: row["lead_day"])
        if subset:
            ax.plot([row["lead_day"] for row in subset], [row["rmse_C"] for row in subset], marker="o", label=event_type)
    ax.set_title("Lead-day RMSE by event type")
    ax.set_xlabel("lead_day")
    ax.set_ylabel("RMSE (deg C)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_heatmap(
    path: Path,
    rows: List[Dict[str, Any]],
    value_key: str,
    title: str,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = np.full((7, 12), np.nan, dtype=np.float64)
    for row in rows:
        lead = int(row["lead_day"])
        month = int(row["month"])
        if 1 <= lead <= 7 and 1 <= month <= 12:
            grid[lead - 1, month - 1] = float(row[value_key])
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    im = ax.imshow(np.ma.masked_invalid(grid), aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("target month")
    ax.set_ylabel("lead day")
    ax.set_xticks(range(12))
    ax.set_xticklabels(range(1, 13))
    ax.set_yticks(range(7))
    ax.set_yticklabels(range(1, 8))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def rows_from_group(
    accs: Dict[Tuple[Any, ...], Dict[str, float]],
    columns: List[str],
    total_sse: float,
) -> List[Dict[str, Any]]:
    rows = []
    for key, acc in accs.items():
        keys = dict(zip(columns, key))
        rows.append(finalize_row(keys, acc, total_sse))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=200)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt = load_checkpoint(args.checkpoint)
    channel_names = ckpt.get("channel_names", build_channel_names(cfg))
    stats = ChannelStats(
        mean=np.asarray(ckpt["stats_mean"], dtype=np.float32),
        std=np.asarray(ckpt["stats_std"], dtype=np.float32),
    )
    attach_runtime_channel_stats(cfg, channel_names, stats)
    output_dir = ensure_dir(args.output or str(Path(cfg["output_dir"]) / "temporal_error_profile"))
    plots_dir = output_dir / "plots"

    dataset = NetCDFSequenceDataset(cfg["data"], args.split, channel_names, stats=stats)
    num_workers = int(cfg["data"].get("num_workers", 0))
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    device = default_device()
    model = build_model(cfg, channel_names).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    groups: Dict[str, Dict[Tuple[Any, ...], Dict[str, float]]] = {
        "by_event_type": defaultdict(init_accumulator),
        "by_lead": defaultdict(init_accumulator),
        "by_month": defaultdict(init_accumulator),
        "by_season": defaultdict(init_accumulator),
        "by_year": defaultdict(init_accumulator),
        "by_lead_month": defaultdict(init_accumulator),
        "by_lead_season": defaultdict(init_accumulator),
        "by_year_month": defaultdict(init_accumulator),
    }
    sample_rows: List[Dict[str, Any]] = []
    total_sse = 0.0
    total_count = 0.0
    pred_len = int(cfg["data"]["pred_len"])

    with torch.no_grad():
        seen_samples = 0
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"diagnose temporal error {args.split}")):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            last_sst = batch["last_sst"].to(device, non_blocking=True)

            if bool(getattr(model, "uses_batch_context", False)):
                out = model(x, last_sst=last_sst, batch_context=_batch_context(batch, device))
            else:
                out = model(x, last_sst=last_sst)
            pred = out["pred"] if isinstance(out, dict) else out
            pred_metric, y_metric, last_metric = restore_sst_for_metrics(batch, pred, y, last_sst, device)
            err = pred_metric - y_metric
            mask_np = mask.detach().cpu().numpy() > 0
            pred_np = pred_metric.detach().cpu().numpy()
            target_np = y_metric.detach().cpu().numpy()
            last_np = last_metric.detach().cpu().numpy()
            err_np = err.detach().cpu().numpy()

            batch_size = int(target_np.shape[0])
            for b in range(batch_size):
                dataset_idx = seen_samples + b
                start = int(dataset.indices[dataset_idx])
                init_date = pd.Timestamp(dataset.times[start + dataset.input_len - 1])
                for lead_idx in range(pred_len):
                    lead_day = int(lead_idx + 1)
                    target_date = pd.Timestamp(dataset.times[start + dataset.input_len + lead_idx])
                    month = int(target_date.month)
                    year = int(target_date.year)
                    season = SEASON_BY_MONTH[month]
                    valid = mask_np[b, lead_idx, 0]
                    if not valid.any():
                        continue
                    true_tendency = target_np[b, lead_idx, 0] - last_np[b, 0]
                    pred_tendency = pred_np[b, lead_idx, 0] - last_np[b, 0]
                    err_2d = err_np[b, lead_idx, 0]

                    all_err = err_2d[valid].astype(np.float64)
                    total_sse += float(np.square(all_err).sum())
                    total_count += float(all_err.size)

                    sample_metrics: Dict[str, Any] = {
                        "sample_id": int(dataset_idx),
                        "init_date": str(init_date.date()),
                        "target_date": str(target_date.date()),
                        "lead_day": lead_day,
                        "year": year,
                        "month": month,
                        "season": season,
                    }
                    for event_type in EVENT_TYPES:
                        region = event_mask(event_type, valid, true_tendency, float(args.threshold))
                        err_vals = err_2d[region].astype(np.float64)
                        true_vals = true_tendency[region].astype(np.float64)
                        pred_vals = pred_tendency[region].astype(np.float64)
                        metrics = safe_metric(err_vals, true_vals, pred_vals)
                        prefix = event_type
                        sample_metrics[f"{prefix}_count"] = metrics["count"]
                        sample_metrics[f"{prefix}_rmse_C"] = metrics["rmse_C"]
                        sample_metrics[f"{prefix}_mae_C"] = metrics["mae_C"]
                        sample_metrics[f"{prefix}_sse"] = metrics["sse"]
                        sample_metrics[f"{prefix}_amp_ratio"] = metrics["pred_true_abs_tendency_ratio"]
                        sample_metrics[f"{prefix}_same_sign"] = metrics["same_sign_ratio"]
                        sample_metrics[f"{prefix}_under_amp"] = metrics["under_amp_ratio"]

                        for group_name, key in {
                            "by_event_type": (event_type,),
                            "by_lead": (event_type, lead_day),
                            "by_month": (event_type, month),
                            "by_season": (event_type, season),
                            "by_year": (event_type, year),
                            "by_lead_month": (event_type, lead_day, month),
                            "by_lead_season": (event_type, lead_day, season),
                            "by_year_month": (event_type, year, month),
                        }.items():
                            update_accumulator(groups[group_name][key], err_vals, true_vals, pred_vals)

                    valid_count = max(sample_metrics["all_count"], 1.0)
                    sample_metrics["strong_abs_fraction"] = sample_metrics["strong_abs_count"] / valid_count
                    sample_rows.append(sample_metrics)
            seen_samples += batch_size

    group_columns = {
        "by_event_type": ["event_type"],
        "by_lead": ["event_type", "lead_day"],
        "by_month": ["event_type", "month"],
        "by_season": ["event_type", "season"],
        "by_year": ["event_type", "year"],
        "by_lead_month": ["event_type", "lead_day", "month"],
        "by_lead_season": ["event_type", "lead_day", "season"],
        "by_year_month": ["event_type", "year", "month"],
    }
    outputs: Dict[str, str] = {}
    finalized: Dict[str, List[Dict[str, Any]]] = {}
    for group_name, accs in groups.items():
        rows = rows_from_group(accs, group_columns[group_name], total_sse)
        rows.sort(key=lambda row: tuple(str(row.get(col, "")) for col in group_columns[group_name]))
        finalized[group_name] = rows
        path = output_dir / f"{group_name}.csv"
        write_csv(path, rows)
        outputs[group_name] = str(path)

    sample_rows.sort(key=lambda row: (row["target_date"], row["lead_day"]))
    write_csv(output_dir / "sample_lead_metrics.csv", sample_rows)
    outputs["sample_lead_metrics"] = str(output_dir / "sample_lead_metrics.csv")
    top_all = sorted(sample_rows, key=lambda row: row["all_sse"], reverse=True)[: int(args.top_k)]
    top_strong = sorted(sample_rows, key=lambda row: row["strong_abs_sse"], reverse=True)[: int(args.top_k)]
    write_csv(output_dir / "top_sample_leads_by_all_sse.csv", top_all)
    write_csv(output_dir / "top_sample_leads_by_strong_sse.csv", top_strong)
    outputs["top_sample_leads_by_all_sse"] = str(output_dir / "top_sample_leads_by_all_sse.csv")
    outputs["top_sample_leads_by_strong_sse"] = str(output_dir / "top_sample_leads_by_strong_sse.csv")

    all_lead = [row for row in finalized["by_lead"] if row["event_type"] == "all"]
    all_month = [row for row in finalized["by_month"] if row["event_type"] == "all"]
    all_year = [row for row in finalized["by_year"] if row["event_type"] == "all"]
    all_lead_month = [row for row in finalized["by_lead_month"] if row["event_type"] == "all"]
    strong_lead_month = [row for row in finalized["by_lead_month"] if row["event_type"] == "strong_abs"]
    strong_warming_lead_month = [row for row in finalized["by_lead_month"] if row["event_type"] == "strong_warming"]
    save_curve(plots_dir / "lead_rmse_curve.png", all_lead, "lead_day", "rmse_C", "Lead-day RMSE", "RMSE (deg C)")
    save_curve(plots_dir / "month_rmse_curve.png", all_month, "month", "rmse_C", "Target-month RMSE", "RMSE (deg C)")
    save_curve(plots_dir / "year_rmse_curve.png", all_year, "year", "rmse_C", "Target-year RMSE", "RMSE (deg C)")
    save_event_lead_curve(plots_dir / "event_lead_rmse_curve.png", finalized["by_lead"])
    save_heatmap(plots_dir / "lead_month_rmse_heatmap.png", all_lead_month, "rmse_C", "All-pixel RMSE by lead and month")
    save_heatmap(
        plots_dir / "lead_month_strong_abs_rmse_heatmap.png",
        strong_lead_month,
        "rmse_C",
        "Strong-abs RMSE by lead and month",
    )
    save_heatmap(
        plots_dir / "lead_month_strong_abs_amp_ratio_heatmap.png",
        strong_lead_month,
        "pred_true_abs_tendency_ratio",
        "Strong-abs pred/true abs tendency by lead and month",
        cmap="coolwarm",
        vmin=0.0,
        vmax=1.0,
    )
    save_heatmap(
        plots_dir / "lead_month_strong_warming_amp_ratio_heatmap.png",
        strong_warming_lead_month,
        "pred_true_abs_tendency_ratio",
        "Strong-warming pred/true abs tendency by lead and month",
        cmap="coolwarm",
        vmin=0.0,
        vmax=1.0,
    )

    event_summary = finalized["by_event_type"]
    top_months = {
        event_type: sorted(
            [row for row in finalized["by_month"] if row["event_type"] == event_type],
            key=lambda row: row["sse"],
            reverse=True,
        )[:5]
        for event_type in EVENT_TYPES
    }
    top_years = {
        event_type: sorted(
            [row for row in finalized["by_year"] if row["event_type"] == event_type],
            key=lambda row: row["sse"],
            reverse=True,
        )[:5]
        for event_type in EVENT_TYPES
    }
    report = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "threshold_C": float(args.threshold),
        "num_samples": len(dataset),
        "overall": {
            "count": total_count,
            "sse": total_sse,
            "rmse_C": math.sqrt(total_sse / total_count) if total_count > 0 else float("nan"),
        },
        "event_summary": event_summary,
        "top_months_by_sse": top_months,
        "top_years_by_sse": top_years,
        "outputs": outputs,
    }
    with open(output_dir / "temporal_error_profile.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=json_default)
    outputs["summary_json"] = str(output_dir / "temporal_error_profile.json")

    print("\n========== TEMPORAL ERROR PROFILE ==========")
    print(f"split: {args.split}")
    print(f"threshold: {float(args.threshold):.3f} C")
    print(f"overall RMSE: {report['overall']['rmse_C']:.4f} C")
    for event_type in EVENT_TYPES:
        row = next((r for r in event_summary if r["event_type"] == event_type), None)
        if row is None:
            continue
        print(
            f"{event_type}: RMSE={row['rmse_C']:.4f} C, "
            f"SSE_frac={row['sse_fraction']:.3f}, "
            f"amp_ratio={row['pred_true_abs_tendency_ratio']:.3f}, "
            f"same_sign={row['same_sign_ratio']:.3f}, "
            f"under_amp={row['same_sign_under_amp_ratio']:.3f}"
        )
        months = ", ".join(str(r["month"]) for r in top_months[event_type][:3])
        years = ", ".join(str(r["year"]) for r in top_years[event_type][:3])
        print(f"  top months: {months}")
        print(f"  top years: {years}")
    print(f"output: {output_dir}")
    print("============================================\n")


if __name__ == "__main__":
    main()

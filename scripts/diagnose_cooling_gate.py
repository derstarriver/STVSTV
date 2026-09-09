from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_sst_with_predicted_proxy import (  # noqa: E402
    batch_context_with_future,
    build_proxy_predictor,
    predicted_future_proxy,
    restore_sst_for_metrics,
    sst_input_from_proxy_batch,
)
from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names  # noqa: E402
from src.stv.model_factory import build_model  # noqa: E402
from src.stv.utils import attach_runtime_channel_stats, default_device, ensure_dir, load_config  # noqa: E402


EVENT_TYPES = ("all", "weak_abs_lt_0.2", "medium_abs_0.2_0.5", "strong_abs", "strong_warming", "strong_cooling")


def load_checkpoint(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def init_acc(gate_thresholds: Sequence[float]) -> Dict[str, float]:
    acc = {
        "count": 0.0,
        "sse": 0.0,
        "sae": 0.0,
        "true_abs": 0.0,
        "pred_abs": 0.0,
        "same_sign": 0.0,
        "under_amp_same_sign": 0.0,
        "gate_sum": 0.0,
        "gate_sq_sum": 0.0,
        "gate_x_true_abs_sum": 0.0,
        "correction_sum": 0.0,
        "correction_abs_sum": 0.0,
        "magnitude_sum": 0.0,
        "pre_delta_sum": 0.0,
        "final_delta_sum": 0.0,
        "pre_delta_abs_sum": 0.0,
        "final_delta_abs_sum": 0.0,
        "negative_correction_abs_sum": 0.0,
    }
    for threshold in gate_thresholds:
        acc[f"gate_gt_{threshold:g}"] = 0.0
    return acc


def update_acc(
    acc: Dict[str, float],
    *,
    err: np.ndarray,
    true_tendency: np.ndarray,
    pred_tendency: np.ndarray,
    gate: np.ndarray,
    correction: np.ndarray,
    magnitude: np.ndarray,
    pre_delta: np.ndarray,
    final_delta: np.ndarray,
    gate_thresholds: Sequence[float],
) -> None:
    if err.size == 0:
        return
    err = np.asarray(err, dtype=np.float64)
    true_tendency = np.asarray(true_tendency, dtype=np.float64)
    pred_tendency = np.asarray(pred_tendency, dtype=np.float64)
    gate = np.asarray(gate, dtype=np.float64)
    correction = np.asarray(correction, dtype=np.float64)
    magnitude = np.asarray(magnitude, dtype=np.float64)
    pre_delta = np.asarray(pre_delta, dtype=np.float64)
    final_delta = np.asarray(final_delta, dtype=np.float64)
    true_abs = np.abs(true_tendency)
    pred_abs = np.abs(pred_tendency)
    same_sign = np.sign(true_tendency) == np.sign(pred_tendency)

    count = float(err.size)
    acc["count"] += count
    acc["sse"] += float(np.square(err).sum())
    acc["sae"] += float(np.abs(err).sum())
    acc["true_abs"] += float(true_abs.sum())
    acc["pred_abs"] += float(pred_abs.sum())
    acc["same_sign"] += float(same_sign.sum())
    acc["under_amp_same_sign"] += float((same_sign & (pred_abs < true_abs)).sum())
    acc["gate_sum"] += float(gate.sum())
    acc["gate_sq_sum"] += float(np.square(gate).sum())
    acc["gate_x_true_abs_sum"] += float((gate * true_abs).sum())
    acc["correction_sum"] += float(correction.sum())
    acc["correction_abs_sum"] += float(np.abs(correction).sum())
    acc["magnitude_sum"] += float(magnitude.sum())
    acc["pre_delta_sum"] += float(pre_delta.sum())
    acc["final_delta_sum"] += float(final_delta.sum())
    acc["pre_delta_abs_sum"] += float(np.abs(pre_delta).sum())
    acc["final_delta_abs_sum"] += float(np.abs(final_delta).sum())
    acc["negative_correction_abs_sum"] += float(np.clip(-correction, 0.0, None).sum())
    for threshold in gate_thresholds:
        acc[f"gate_gt_{threshold:g}"] += float((gate > float(threshold)).sum())


def finalize_acc(acc: Dict[str, float], gate_thresholds: Sequence[float], total_sse: Optional[float] = None) -> Dict[str, float]:
    count = acc["count"]
    sse = acc["sse"]
    same = acc["same_sign"]
    gate_mean = acc["gate_sum"] / count if count > 0 else float("nan")
    gate_var = acc["gate_sq_sum"] / count - gate_mean * gate_mean if count > 0 else float("nan")
    out = {
        "count": count,
        "rmse_C": math.sqrt(sse / count) if count > 0 else float("nan"),
        "mae_C": acc["sae"] / count if count > 0 else float("nan"),
        "sse": sse,
        "amp_ratio": acc["pred_abs"] / acc["true_abs"] if acc["true_abs"] > 0 else float("nan"),
        "same_sign_ratio": same / count if count > 0 else float("nan"),
        "under_amp_given_same_sign": acc["under_amp_same_sign"] / same if same > 0 else float("nan"),
        "mean_true_abs_tendency_C": acc["true_abs"] / count if count > 0 else float("nan"),
        "mean_pred_abs_tendency_C": acc["pred_abs"] / count if count > 0 else float("nan"),
        "gate_mean": gate_mean,
        "gate_std": math.sqrt(max(gate_var, 0.0)) if np.isfinite(gate_var) else float("nan"),
        "gate_true_abs_weighted_mean": acc["gate_x_true_abs_sum"] / acc["true_abs"] if acc["true_abs"] > 0 else float("nan"),
        "correction_mean_C": acc["correction_sum"] / count if count > 0 else float("nan"),
        "correction_abs_mean_C": acc["correction_abs_sum"] / count if count > 0 else float("nan"),
        "negative_correction_abs_mean_C": acc["negative_correction_abs_sum"] / count if count > 0 else float("nan"),
        "magnitude_mean_C": acc["magnitude_sum"] / count if count > 0 else float("nan"),
        "pre_delta_mean_C": acc["pre_delta_sum"] / count if count > 0 else float("nan"),
        "final_delta_mean_C": acc["final_delta_sum"] / count if count > 0 else float("nan"),
        "pre_delta_abs_mean_C": acc["pre_delta_abs_sum"] / count if count > 0 else float("nan"),
        "final_delta_abs_mean_C": acc["final_delta_abs_sum"] / count if count > 0 else float("nan"),
    }
    if total_sse is not None:
        out["sse_fraction"] = sse / total_sse if total_sse > 0 else float("nan")
    for threshold in gate_thresholds:
        out[f"gate_gt_{threshold:g}_ratio"] = acc[f"gate_gt_{threshold:g}"] / count if count > 0 else float("nan")
    return out


def event_region(event_type: str, valid: np.ndarray, true_tendency: np.ndarray, threshold: float) -> np.ndarray:
    abs_tendency = np.abs(true_tendency)
    if event_type == "all":
        return valid
    if event_type == "weak_abs_lt_0.2":
        return valid & (abs_tendency < 0.2)
    if event_type == "medium_abs_0.2_0.5":
        return valid & (abs_tendency >= 0.2) & (abs_tendency < threshold)
    if event_type == "strong_abs":
        return valid & (abs_tendency >= threshold)
    if event_type == "strong_warming":
        return valid & (true_tendency >= threshold)
    if event_type == "strong_cooling":
        return valid & (true_tendency <= -threshold)
    raise ValueError(f"Unsupported event type: {event_type}")


def target_months_from_context(batch: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    if "target_month_sin" not in batch or "target_month_cos" not in batch:
        return torch.zeros_like(batch["lead_norm"].to(device), dtype=torch.long)
    sin_v = batch["target_month_sin"].to(device)
    cos_v = batch["target_month_cos"].to(device)
    angle = torch.atan2(sin_v, cos_v)
    angle = torch.where(angle < 0, angle + 2.0 * math.pi, angle)
    month_zero = torch.round(angle * 12.0 / (2.0 * math.pi)).to(torch.long) % 12
    return month_zero + 1


def build_sst_and_proxy_models(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    sst_cfg = load_config(args.config)
    sst_ckpt = load_checkpoint(args.checkpoint)
    sst_channel_names = sst_ckpt.get("channel_names", build_channel_names(sst_cfg))
    sst_stats = ChannelStats(
        mean=np.asarray(sst_ckpt["stats_mean"], dtype=np.float32),
        std=np.asarray(sst_ckpt["stats_std"], dtype=np.float32),
    )
    attach_runtime_channel_stats(sst_cfg, sst_channel_names, sst_stats)
    sst_model = build_model(sst_cfg, sst_channel_names).to(device)
    sst_model.load_state_dict(sst_ckpt["model"])
    if not bool(getattr(sst_model, "uses_batch_context", False)):
        raise ValueError("Cooling gate diagnosis expects a model that uses batch_context.")

    payload: Dict[str, Any] = {
        "sst_cfg": sst_cfg,
        "sst_model": sst_model,
        "sst_channel_names": sst_channel_names,
        "sst_stats": sst_stats,
        "proxy_cfg": None,
        "proxy_model": None,
        "proxy_channel_names": None,
        "proxy_input_stats": None,
        "proxy_stats": None,
        "target_indices": None,
    }

    if args.proxy_config or args.proxy_checkpoint:
        if not args.proxy_config or not args.proxy_checkpoint:
            raise ValueError("--proxy-config and --proxy-checkpoint must be provided together.")
        proxy_cfg = load_config(args.proxy_config)
        proxy_ckpt = load_checkpoint(args.proxy_checkpoint)
        proxy_channel_names = proxy_ckpt.get("channel_names", build_channel_names(proxy_cfg))
        proxy_names = proxy_ckpt.get("proxy_names", proxy_cfg["data"].get("return_future_wind_proxy_channels", []))
        sst_proxy_names = list(sst_cfg["data"].get("return_future_wind_proxy_channels", []))
        if list(proxy_names) != sst_proxy_names:
            raise ValueError(f"Proxy channels must match SST config: proxy={proxy_names}, sst={sst_proxy_names}")
        target_leads = proxy_ckpt.get(
            "target_leads",
            proxy_cfg.get("model", {}).get("future_proxy_predictor", {}).get("target_leads", [1, 2, 3, 4, 5]),
        )
        proxy_model = build_proxy_predictor(proxy_cfg, proxy_ckpt, proxy_channel_names, proxy_names).to(device)
        proxy_model.load_state_dict(proxy_ckpt["model"])
        payload.update(
            {
                "proxy_cfg": proxy_cfg,
                "proxy_model": proxy_model,
                "proxy_channel_names": proxy_channel_names,
                "proxy_input_stats": ChannelStats(
                    mean=np.asarray(proxy_ckpt["input_stats_mean"], dtype=np.float32),
                    std=np.asarray(proxy_ckpt["input_stats_std"], dtype=np.float32),
                ),
                "proxy_stats": ChannelStats(
                    mean=np.asarray(proxy_ckpt["proxy_stats_mean"], dtype=np.float32),
                    std=np.asarray(proxy_ckpt["proxy_stats_std"], dtype=np.float32),
                ),
                "target_indices": [int(lead) - 1 for lead in target_leads],
            }
        )
    return payload


@torch.no_grad()
def evaluate_gate(args: argparse.Namespace, state: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    sst_cfg = state["sst_cfg"]
    sst_model = state["sst_model"]
    sst_stats = state["sst_stats"]
    proxy_cfg = state["proxy_cfg"]
    proxy_model = state["proxy_model"]
    gate_thresholds = [float(v) for v in args.gate_thresholds]
    pred_len = int(sst_cfg["data"]["pred_len"])

    if proxy_cfg is not None:
        dataset_cfg = proxy_cfg["data"]
        channel_names = state["proxy_channel_names"]
        stats = state["proxy_input_stats"]
    else:
        dataset_cfg = sst_cfg["data"]
        channel_names = state["sst_channel_names"]
        stats = state["sst_stats"]
    dataset = NetCDFSequenceDataset(dataset_cfg, args.split, channel_names, stats=stats)
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size or sst_cfg["training"].get("batch_size", 4)),
        shuffle=False,
        num_workers=int(dataset_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(dataset_cfg.get("num_workers", 0)) > 0,
    )

    modes = list(args.modes)
    if "predicted_proxy" in modes and proxy_model is None:
        raise ValueError("Mode predicted_proxy requires --proxy-config and --proxy-checkpoint.")

    totals = {
        mode: {
            "by_event": {event_type: init_acc(gate_thresholds) for event_type in EVENT_TYPES},
            "by_lead_event": {(lead + 1, event_type): init_acc(gate_thresholds) for lead in range(pred_len) for event_type in EVENT_TYPES},
            "by_month_event": {(month, event_type): init_acc(gate_thresholds) for month in range(1, 13) for event_type in EVENT_TYPES},
        }
        for mode in modes
    }

    sst_model.eval()
    if proxy_model is not None:
        proxy_model.eval()

    for batch_idx, batch in enumerate(tqdm(loader, desc=f"diagnose cooling gate {args.split}")):
        if args.max_batches is not None and batch_idx >= int(args.max_batches):
            break
        if proxy_cfg is not None:
            x_proxy = batch["x"].to(device, non_blocking=True)
            x_sst = sst_input_from_proxy_batch(
                x_proxy,
                state["proxy_channel_names"],
                torch.as_tensor(state["proxy_input_stats"].mean, dtype=torch.float32),
                torch.as_tensor(np.maximum(state["proxy_input_stats"].std, 1e-6), dtype=torch.float32),
                float(sst_stats.mean[0]),
                float(sst_stats.std[0]),
            )
        else:
            x_sst = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        last_sst = batch["last_sst"].to(device, non_blocking=True)
        real_future = batch["future_forcing"].to(device, non_blocking=True)
        months = target_months_from_context(batch, device).detach().cpu().numpy()

        for mode in modes:
            if mode == "true_proxy":
                future = real_future
            elif mode == "zero_proxy":
                future = torch.zeros_like(real_future)
            elif mode == "predicted_proxy":
                future = predicted_future_proxy(
                    proxy_model,
                    batch,
                    device,
                    torch.as_tensor(state["proxy_stats"].mean, dtype=torch.float32),
                    torch.as_tensor(np.maximum(state["proxy_stats"].std, 1e-6), dtype=torch.float32),
                    pred_len,
                    state["target_indices"],
                    amp=bool(args.amp and torch.cuda.is_available()),
                )
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            context = batch_context_with_future(batch, future, device)
            with torch.amp.autocast("cuda", enabled=bool(args.amp and torch.cuda.is_available())):
                out = sst_model(x_sst, last_sst=last_sst, return_components=True, batch_context=context)
            if not isinstance(out, dict) or "cooling_proxy_gate" not in out:
                raise ValueError("Model did not return cooling_proxy_gate. Check cooling_proxy_correction.enabled.")
            pred = out["pred"]
            pred_metric, y_metric, last_metric = restore_sst_for_metrics(batch, pred, y, last_sst, device)
            true_tendency = y_metric - last_metric[:, None]
            pred_tendency = pred_metric - last_metric[:, None]
            err = pred_metric - y_metric
            valid = mask > 0

            err_np = err.detach().float().cpu().numpy()
            true_np = true_tendency.detach().float().cpu().numpy()
            pred_tend_np = pred_tendency.detach().float().cpu().numpy()
            valid_np = valid.detach().cpu().numpy()
            gate_np = out["cooling_proxy_gate"].detach().float().cpu().numpy()
            correction_np = out["cooling_proxy_correction"].detach().float().cpu().numpy()
            magnitude_np = out["cooling_proxy_magnitude"].detach().float().cpu().numpy()
            pre_delta_np = out["amp_pre_cooling_delta"].detach().float().cpu().numpy()
            final_delta_np = out["amp_corrected_delta"].detach().float().cpu().numpy()

            for event_type in EVENT_TYPES:
                region = event_region(event_type, valid_np, true_np, float(args.threshold))
                update_acc(
                    totals[mode]["by_event"][event_type],
                    err=err_np[region],
                    true_tendency=true_np[region],
                    pred_tendency=pred_tend_np[region],
                    gate=gate_np[region],
                    correction=correction_np[region],
                    magnitude=magnitude_np[region],
                    pre_delta=pre_delta_np[region],
                    final_delta=final_delta_np[region],
                    gate_thresholds=gate_thresholds,
                )
                for lead_idx in range(pred_len):
                    lead_region = region[:, lead_idx]
                    update_acc(
                        totals[mode]["by_lead_event"][(lead_idx + 1, event_type)],
                        err=err_np[:, lead_idx][lead_region],
                        true_tendency=true_np[:, lead_idx][lead_region],
                        pred_tendency=pred_tend_np[:, lead_idx][lead_region],
                        gate=gate_np[:, lead_idx][lead_region],
                        correction=correction_np[:, lead_idx][lead_region],
                        magnitude=magnitude_np[:, lead_idx][lead_region],
                        pre_delta=pre_delta_np[:, lead_idx][lead_region],
                        final_delta=final_delta_np[:, lead_idx][lead_region],
                        gate_thresholds=gate_thresholds,
                    )
                for month in range(1, 13):
                    month_mask = months == month
                    if not np.any(month_mask):
                        continue
                    month_region = region & month_mask[:, :, None, None, None]
                    update_acc(
                        totals[mode]["by_month_event"][(month, event_type)],
                        err=err_np[month_region],
                        true_tendency=true_np[month_region],
                        pred_tendency=pred_tend_np[month_region],
                        gate=gate_np[month_region],
                        correction=correction_np[month_region],
                        magnitude=magnitude_np[month_region],
                        pre_delta=pre_delta_np[month_region],
                        final_delta=final_delta_np[month_region],
                        gate_thresholds=gate_thresholds,
                    )

    results: Dict[str, Any] = {}
    for mode in modes:
        total_sse = totals[mode]["by_event"]["all"]["sse"]
        results[mode] = {
            "by_event": {
                event_type: finalize_acc(acc, gate_thresholds, total_sse)
                for event_type, acc in totals[mode]["by_event"].items()
            },
            "by_lead_event": {
                f"day{lead}/{event_type}": finalize_acc(acc, gate_thresholds, total_sse)
                for (lead, event_type), acc in totals[mode]["by_lead_event"].items()
            },
            "by_month_event": {
                f"month{month}/{event_type}": finalize_acc(acc, gate_thresholds, total_sse)
                for (month, event_type), acc in totals[mode]["by_month_event"].items()
            },
        }
    return results


def flatten_rows(results: Dict[str, Any], key: str) -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    for mode, mode_payload in results.items():
        for name, metrics in mode_payload[key].items():
            row: Dict[str, Any] = {"mode": mode, **metrics}
            if key == "by_event":
                row["event_type"] = name
            elif key == "by_lead_event":
                lead, event_type = name.split("/", 1)
                row["lead_day"] = int(lead.replace("day", ""))
                row["event_type"] = event_type
            elif key == "by_month_event":
                month, event_type = name.split("/", 1)
                row["month"] = int(month.replace("month", ""))
                row["event_type"] = event_type
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--proxy-config", default=None)
    parser.add_argument("--proxy-checkpoint", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--gate-thresholds", nargs="+", type=float, default=[0.2, 0.5, 0.8])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        choices=["true_proxy", "predicted_proxy", "zero_proxy"],
    )
    args = parser.parse_args()

    if args.modes is None:
        args.modes = ["true_proxy", "zero_proxy"]
        if args.proxy_config and args.proxy_checkpoint:
            args.modes.insert(1, "predicted_proxy")

    out_dir = ensure_dir(args.output)
    device = default_device()
    state = build_sst_and_proxy_models(args, device)
    results = evaluate_gate(args, state, device)

    payload = {
        "split": args.split,
        "threshold": float(args.threshold),
        "gate_thresholds": [float(v) for v in args.gate_thresholds],
        "config": args.config,
        "checkpoint": args.checkpoint,
        "proxy_config": args.proxy_config,
        "proxy_checkpoint": args.proxy_checkpoint,
        "modes": list(args.modes),
        "results": results,
    }
    with open(out_dir / "cooling_gate_diagnosis.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    write_csv(out_dir / "summary_by_mode_event.csv", flatten_rows(results, "by_event"))
    write_csv(out_dir / "lead_by_mode_event.csv", flatten_rows(results, "by_lead_event"))
    write_csv(out_dir / "month_by_mode_event.csv", flatten_rows(results, "by_month_event"))

    print()
    print("========== COOLING GATE DIAGNOSIS ==========")
    print(f"split: {args.split}")
    print(f"output: {out_dir}")
    for mode in args.modes:
        by_event = results[mode]["by_event"]
        strong_cooling = by_event["strong_cooling"]
        strong_warming = by_event["strong_warming"]
        strong_abs = by_event["strong_abs"]
        print(
            f"{mode}: "
            f"strong_gate={strong_abs['gate_mean']:.3f} "
            f"warming_gate={strong_warming['gate_mean']:.3f} "
            f"cooling_gate={strong_cooling['gate_mean']:.3f} "
            f"warming_corr={strong_warming['negative_correction_abs_mean_C']:.4f} "
            f"cooling_corr={strong_cooling['negative_correction_abs_mean_C']:.4f} "
            f"warming_rmse={strong_warming['rmse_C']:.4f} "
            f"cooling_rmse={strong_cooling['rmse_C']:.4f}"
        )
    print("============================================")


if __name__ == "__main__":
    main()

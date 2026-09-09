from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names  # noqa: E402
from src.stv.engine import _batch_context  # noqa: E402
from src.stv.model_factory import build_model  # noqa: E402
from src.stv.utils import attach_runtime_channel_stats, default_device, ensure_dir, load_config  # noqa: E402


EVENT_TYPES = ("all", "strong_abs", "strong_warming", "strong_cooling")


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


def init_acc() -> Dict[str, float]:
    return {
        "count": 0.0,
        "sse": 0.0,
        "sae": 0.0,
        "true_abs": 0.0,
        "pred_abs": 0.0,
        "same_sign": 0.0,
        "under_amp_same_sign": 0.0,
        "over_amp_same_sign": 0.0,
    }


def update(acc: Dict[str, float], err: np.ndarray, true_tendency: np.ndarray, pred_tendency: np.ndarray) -> None:
    if err.size == 0:
        return
    err = np.asarray(err, dtype=np.float64)
    true_tendency = np.asarray(true_tendency, dtype=np.float64)
    pred_tendency = np.asarray(pred_tendency, dtype=np.float64)
    true_abs = np.abs(true_tendency)
    pred_abs = np.abs(pred_tendency)
    same_sign = np.sign(true_tendency) == np.sign(pred_tendency)
    acc["count"] += float(err.size)
    acc["sse"] += float(np.square(err).sum())
    acc["sae"] += float(np.abs(err).sum())
    acc["true_abs"] += float(true_abs.sum())
    acc["pred_abs"] += float(pred_abs.sum())
    acc["same_sign"] += float(same_sign.sum())
    acc["under_amp_same_sign"] += float((same_sign & (pred_abs < true_abs)).sum())
    acc["over_amp_same_sign"] += float((same_sign & (pred_abs > true_abs)).sum())


def finalize(event_type: str, lead_day: int, acc: Dict[str, float], total_sse: float) -> Dict[str, Any]:
    count = acc["count"]
    sse = acc["sse"]
    same = acc["same_sign"]
    return {
        "event_type": event_type,
        "lead_day": lead_day,
        "count": count,
        "sse": sse,
        "sse_fraction": sse / total_sse if total_sse > 0 else float("nan"),
        "rmse_C": math.sqrt(sse / count) if count > 0 else float("nan"),
        "mae_C": acc["sae"] / count if count > 0 else float("nan"),
        "amp_ratio": acc["pred_abs"] / acc["true_abs"] if acc["true_abs"] > 0 else float("nan"),
        "same_sign_ratio": same / count if count > 0 else float("nan"),
        "under_amp_given_same_sign": acc["under_amp_same_sign"] / same if same > 0 else float("nan"),
        "over_amp_given_same_sign": acc["over_amp_same_sign"] / same if same > 0 else float("nan"),
        "mean_true_abs_tendency_C": acc["true_abs"] / count if count > 0 else float("nan"),
        "mean_pred_abs_tendency_C": acc["pred_abs"] / count if count > 0 else float("nan"),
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


def event_region(event_type: str, valid: np.ndarray, true_tendency: np.ndarray, threshold: float) -> np.ndarray:
    if event_type == "all":
        return valid
    if event_type == "strong_abs":
        return valid & (np.abs(true_tendency) >= threshold)
    if event_type == "strong_warming":
        return valid & (true_tendency >= threshold)
    if event_type == "strong_cooling":
        return valid & (true_tendency <= -threshold)
    raise ValueError(f"Unknown event_type={event_type}.")


def model_forward(model: torch.nn.Module, batch: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    x = batch["x"].to(device, non_blocking=True)
    last_sst = batch["last_sst"].to(device, non_blocking=True)
    if bool(getattr(model, "uses_batch_context", False)):
        out = model(x, last_sst=last_sst, batch_context=_batch_context(batch, device))
    else:
        out = model(x, last_sst=last_sst)
    return out["pred"] if isinstance(out, dict) else out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt = load_checkpoint(args.checkpoint)
    channel_names = ckpt.get("channel_names", build_channel_names(cfg))
    stats = ChannelStats(
        mean=np.asarray(ckpt["stats_mean"], dtype=np.float32),
        std=np.asarray(ckpt["stats_std"], dtype=np.float32),
    )
    attach_runtime_channel_stats(cfg, channel_names, stats)
    output_dir = ensure_dir(args.output or str(Path(cfg["output_dir"]) / "amp_by_lead"))

    dataset = NetCDFSequenceDataset(cfg["data"], args.split, channel_names, stats=stats)
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(cfg["data"].get("num_workers", 0)) > 0,
    )

    device = default_device()
    model = build_model(cfg, channel_names).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    pred_len = int(cfg["data"]["pred_len"])
    accs = defaultdict(init_acc)
    total_sse = 0.0
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"diagnose amp by lead {args.split}")):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            pred = model_forward(model, batch, device)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            last_sst = batch["last_sst"].to(device, non_blocking=True)
            pred_metric, y_metric, last_metric = restore_sst_for_metrics(batch, pred, y, last_sst, device)
            err = (pred_metric - y_metric).detach().cpu().numpy()
            target = y_metric.detach().cpu().numpy()
            pred_np = pred_metric.detach().cpu().numpy()
            last_np = last_metric.detach().cpu().numpy()
            valid = mask.detach().cpu().numpy() > 0
            total_sse += float(np.square(err[valid]).sum())
            for lead_idx in range(pred_len):
                true_tendency = target[:, lead_idx, 0] - last_np[:, 0]
                pred_tendency = pred_np[:, lead_idx, 0] - last_np[:, 0]
                err_lead = err[:, lead_idx, 0]
                valid_lead = valid[:, lead_idx, 0]
                for event_type in EVENT_TYPES:
                    region = event_region(event_type, valid_lead, true_tendency, float(args.threshold))
                    update(
                        accs[(event_type, lead_idx + 1)],
                        err_lead[region],
                        true_tendency[region],
                        pred_tendency[region],
                    )

    rows = [
        finalize(event_type, lead_day, accs[(event_type, lead_day)], total_sse)
        for event_type in EVENT_TYPES
        for lead_day in range(1, pred_len + 1)
    ]
    write_csv(output_dir / "amp_by_lead.csv", rows)
    report = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "threshold_C": float(args.threshold),
        "rows": rows,
    }
    with open(output_dir / "amp_by_lead.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n========== AMP RATIO BY LEAD ==========")
    for event_type in EVENT_TYPES:
        subset = [row for row in rows if row["event_type"] == event_type]
        values = ", ".join(f"d{row['lead_day']}={row['amp_ratio']:.3f}" for row in subset)
        under = ", ".join(f"d{row['lead_day']}={row['under_amp_given_same_sign']:.3f}" for row in subset)
        print(f"{event_type} amp_ratio: {values}")
        print(f"{event_type} under_amp: {under}")
    print(f"output: {output_dir}")
    print("=======================================\n")


if __name__ == "__main__":
    main()

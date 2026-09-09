from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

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
DEFAULT_MASKS = ("full", "none", "prefix1", "prefix3", "prefix5", "suffix3", "only1", "only4", "only7")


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


def update_acc(acc: Dict[str, float], err: np.ndarray, true_tendency: np.ndarray, pred_tendency: np.ndarray) -> None:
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


def finalize_acc(acc: Dict[str, float], total_sse: float) -> Dict[str, float]:
    count = acc["count"]
    sse = acc["sse"]
    same = acc["same_sign"]
    return {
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


def parse_lead_set(expr: str, pred_len: int) -> List[int]:
    leads = set()
    for raw_token in expr.split(","):
        token = raw_token.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"Invalid lead range {token!r}.")
            leads.update(range(start, end + 1))
        else:
            leads.add(int(token))
    bad = sorted(lead for lead in leads if lead < 1 or lead > pred_len)
    if bad:
        raise ValueError(f"Lead days out of range 1..{pred_len}: {bad}")
    return sorted(leads)


def parse_mask_spec(spec: str, pred_len: int) -> Tuple[str, List[int]]:
    raw = spec.strip()
    if not raw:
        raise ValueError("Empty mask spec.")
    normalized = raw.lower().replace(" ", "").replace("day", "")
    all_leads = list(range(1, pred_len + 1))
    if normalized in {"full", "all", "keepall"}:
        return "full", all_leads
    if normalized in {"none", "zero", "nofuture", "dropall"}:
        return "none", []
    if normalized.startswith("keep:"):
        keep = parse_lead_set(normalized.split(":", 1)[1], pred_len)
        return f"keep_{'_'.join(map(str, keep))}", keep
    if normalized.startswith("drop:"):
        drop = set(parse_lead_set(normalized.split(":", 1)[1], pred_len))
        keep = [lead for lead in all_leads if lead not in drop]
        return f"drop_{'_'.join(map(str, sorted(drop)))}", keep
    match = re.fullmatch(r"(?:only|single|d)(\d+)", normalized)
    if match:
        lead = int(match.group(1))
        return f"only{lead}", parse_lead_set(str(lead), pred_len)
    match = re.fullmatch(r"prefix(\d+)", normalized)
    if match:
        n = min(int(match.group(1)), pred_len)
        keep = list(range(1, n + 1))
        return f"prefix{n}", keep
    match = re.fullmatch(r"(?:suffix|late)(\d+)", normalized)
    if match:
        n = min(int(match.group(1)), pred_len)
        keep = list(range(pred_len - n + 1, pred_len + 1))
        return f"suffix{n}", keep
    match = re.fullmatch(r"early(\d+)", normalized)
    if match:
        n = min(int(match.group(1)), pred_len)
        keep = list(range(1, n + 1))
        return f"early{n}", keep
    match = re.fullmatch(r"mid(\d+)", normalized)
    if match:
        n = min(int(match.group(1)), pred_len)
        start = max((pred_len - n) // 2 + 1, 1)
        keep = list(range(start, start + n))
        return f"mid{n}", keep
    if re.fullmatch(r"\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*", normalized):
        keep = parse_lead_set(normalized, pred_len)
        return f"keep_{'_'.join(map(str, keep))}", keep
    raise ValueError(f"Unsupported mask spec {spec!r}. Examples: full, none, prefix3, suffix3, only7, keep:1-3, drop:5-7.")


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
    fill: str,
) -> Dict[str, torch.Tensor]:
    context = _batch_context(batch, device)
    if "future_forcing" not in context:
        raise ValueError("This diagnostic requires batch['future_forcing']; set data.return_future_forcing_channels.")
    future = context["future_forcing"].clone()
    mask = future_mask_tensor(keep_leads, pred_len, future.device, future.dtype)
    if fill == "zero":
        future = future * mask
    else:
        raise ValueError(f"Unsupported --fill={fill!r}. Currently only zero is implemented.")
    context["future_forcing"] = future
    return context


def model_forward(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    keep_leads: Sequence[int],
    pred_len: int,
    fill: str,
) -> torch.Tensor:
    x = batch["x"].to(device, non_blocking=True)
    last_sst = batch["last_sst"].to(device, non_blocking=True)
    if not bool(getattr(model, "uses_batch_context", False)):
        raise ValueError("Future wind masking requires a model that consumes batch_context.")
    out = model(x, last_sst=last_sst, batch_context=masked_context(batch, device, keep_leads, pred_len, fill))
    return out["pred"] if isinstance(out, dict) else out


def evaluate_mask(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    mask_name: str,
    keep_leads: Sequence[int],
    pred_len: int,
    threshold: float,
    fill: str,
    max_batches: int | None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    total_acc = init_acc()
    event_accs = defaultdict(init_acc)
    lead_accs = defaultdict(init_acc)

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"mask {mask_name}", leave=False)):
            if max_batches is not None and batch_idx >= max_batches:
                break
            pred = model_forward(model, batch, device, keep_leads, pred_len, fill)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            last_sst = batch["last_sst"].to(device, non_blocking=True)
            pred_metric, y_metric, last_metric = restore_sst_for_metrics(batch, pred, y, last_sst, device)

            err = (pred_metric - y_metric).detach().cpu().numpy()
            target = y_metric.detach().cpu().numpy()
            pred_np = pred_metric.detach().cpu().numpy()
            last_np = last_metric.detach().cpu().numpy()
            valid = mask.detach().cpu().numpy() > 0

            for lead_idx in range(pred_len):
                true_tendency = target[:, lead_idx, 0] - last_np[:, 0]
                pred_tendency = pred_np[:, lead_idx, 0] - last_np[:, 0]
                err_lead = err[:, lead_idx, 0]
                valid_lead = valid[:, lead_idx, 0]
                update_acc(total_acc, err_lead[valid_lead], true_tendency[valid_lead], pred_tendency[valid_lead])
                for event_type in EVENT_TYPES:
                    region = event_region(event_type, valid_lead, true_tendency, threshold)
                    update_acc(event_accs[event_type], err_lead[region], true_tendency[region], pred_tendency[region])
                    update_acc(
                        lead_accs[(event_type, lead_idx + 1)],
                        err_lead[region],
                        true_tendency[region],
                        pred_tendency[region],
                    )

    total = finalize_acc(total_acc, total_acc["sse"])
    summary = {
        "mask_name": mask_name,
        "keep_leads": ",".join(str(lead) for lead in keep_leads) if keep_leads else "",
        "fill": fill,
        "overall_count": total["count"],
        "overall_sse": total["sse"],
        "overall_rmse_C": total["rmse_C"],
        "overall_mae_C": total["mae_C"],
        "overall_amp_ratio": total["amp_ratio"],
        "overall_same_sign_ratio": total["same_sign_ratio"],
        "overall_under_amp_given_same_sign": total["under_amp_given_same_sign"],
    }

    event_rows = []
    for event_type in EVENT_TYPES:
        row = finalize_acc(event_accs[event_type], total_acc["sse"])
        row.update({"mask_name": mask_name, "keep_leads": summary["keep_leads"], "fill": fill, "event_type": event_type})
        event_rows.append(row)

    lead_rows = []
    for event_type in EVENT_TYPES:
        for lead_day in range(1, pred_len + 1):
            row = finalize_acc(lead_accs[(event_type, lead_day)], total_acc["sse"])
            row.update(
                {
                    "mask_name": mask_name,
                    "keep_leads": summary["keep_leads"],
                    "fill": fill,
                    "event_type": event_type,
                    "lead_day": lead_day,
                }
            )
            lead_rows.append(row)
    return summary, event_rows, lead_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Eval-time future wind lead masking diagnostic.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--masks", nargs="+", default=list(DEFAULT_MASKS))
    parser.add_argument("--fill", default="zero", choices=["zero"])
    parser.add_argument("--output", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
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
    pred_len = int(cfg["data"]["pred_len"])
    mask_specs = [parse_mask_spec(spec, pred_len) for spec in args.masks]
    output_dir = ensure_dir(args.output or str(Path(cfg["output_dir"]) / "future_wind_masking"))

    dataset = NetCDFSequenceDataset(cfg["data"], args.split, channel_names, stats=stats)
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size or cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(cfg["data"].get("num_workers", 0)) > 0,
    )

    device = default_device()
    model = build_model(cfg, channel_names).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    summaries: List[Dict[str, Any]] = []
    event_rows: List[Dict[str, Any]] = []
    lead_rows: List[Dict[str, Any]] = []
    for mask_name, keep_leads in mask_specs:
        summary, events, leads = evaluate_mask(
            model,
            loader,
            device,
            mask_name=mask_name,
            keep_leads=keep_leads,
            pred_len=pred_len,
            threshold=float(args.threshold),
            fill=args.fill,
            max_batches=args.max_batches,
        )
        summaries.append(summary)
        event_rows.extend(events)
        lead_rows.extend(leads)

    write_csv(output_dir / "mask_summary.csv", summaries)
    write_csv(output_dir / "event_summary.csv", event_rows)
    write_csv(output_dir / "lead_metrics.csv", lead_rows)
    report = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "threshold_C": float(args.threshold),
        "fill": args.fill,
        "mask_specs": [{"mask_name": name, "keep_leads": keep} for name, keep in mask_specs],
        "summary": summaries,
        "event_summary": event_rows,
        "lead_metrics": lead_rows,
    }
    with open(output_dir / "future_wind_masking.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n========== FUTURE WIND MASKING ==========")
    strong = {row["mask_name"]: row for row in event_rows if row["event_type"] == "strong_abs"}
    warming = {row["mask_name"]: row for row in event_rows if row["event_type"] == "strong_warming"}
    cooling = {row["mask_name"]: row for row in event_rows if row["event_type"] == "strong_cooling"}
    day7 = {
        row["mask_name"]: row
        for row in lead_rows
        if row["event_type"] == "all" and int(row["lead_day"]) == pred_len
    }
    for summary in summaries:
        name = summary["mask_name"]
        print(
            f"{name:>10s} keep=[{summary['keep_leads'] or 'none'}] "
            f"overall={summary['overall_rmse_C']:.4f} "
            f"day{pred_len}={day7[name]['rmse_C']:.4f} "
            f"strong={strong[name]['rmse_C']:.4f} "
            f"warming={warming[name]['rmse_C']:.4f} "
            f"cooling={cooling[name]['rmse_C']:.4f} "
            f"warm_amp={warming[name]['amp_ratio']:.3f} "
            f"warm_same={warming[name]['same_sign_ratio']:.3f}"
        )
    print(f"output: {output_dir}")
    print("=========================================\n")


if __name__ == "__main__":
    main()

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

from experiments.amp_mechanism.cooling_risk_model import CoolingRiskPredictor  # noqa: E402
from scripts.evaluate_sst_with_predicted_proxy import (  # noqa: E402
    batch_context_with_future,
    build_proxy_predictor,
    event_region,
    finalize_acc,
    init_acc,
    load_checkpoint,
    loss_kwargs,
    predicted_future_proxy,
    restore_sst_for_metrics,
    sst_input_from_proxy_batch,
    update_acc,
)
from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names  # noqa: E402
from src.stv.engine import make_loss  # noqa: E402
from src.stv.model_factory import build_model  # noqa: E402
from src.stv.utils import attach_runtime_channel_stats, default_device, ensure_dir, load_config  # noqa: E402


EVENT_TYPES = ("all", "strong_abs", "strong_warming", "strong_cooling")
TIME_KEYS = ("target_doy_sin", "target_doy_cos", "target_month_sin", "target_month_cos", "lead_norm")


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


def build_risk_model(risk_cfg: Dict[str, Any], risk_ckpt: Dict[str, Any], device: torch.device) -> CoolingRiskPredictor:
    model_cfg = risk_cfg.get("model", {}).get("cooling_risk", {})
    channel_names = risk_ckpt.get("channel_names", build_channel_names(risk_cfg))
    proxy_names = risk_ckpt.get("proxy_names", [])
    future_proxy_mode = str(risk_ckpt.get("future_proxy_mode", model_cfg.get("future_proxy_mode", "none"))).lower()
    future_channels = len(proxy_names) if future_proxy_mode not in {"none", "history_only", "off"} else 0
    model = CoolingRiskPredictor(
        in_channels=len(channel_names),
        pred_len=int(risk_cfg["data"]["pred_len"]),
        out_channels=int(model_cfg.get("out_channels", 2)),
        base_dim=int(model_cfg.get("base_dim", 24)),
        head_hidden_dim=int(model_cfg.get("head_hidden_dim", 48)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        temporal_modes=list(model_cfg.get("temporal_modes", ["mean_last", "convgru", "convgru"])),
        use_coord_channels=bool(model_cfg.get("use_coord_channels", True)),
        use_time_context=bool(model_cfg.get("use_time_context", True)),
        future_proxy_channels=future_channels,
        future_proxy_hidden_dim=int(model_cfg.get("future_proxy_hidden_dim", 16)),
    ).to(device)
    model.load_state_dict(risk_ckpt["model"])
    return model


def context_time(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: batch[key].to(device, non_blocking=True) for key in TIME_KEYS if key in batch}


def renormalize_x(
    x: torch.Tensor,
    source_stats: ChannelStats,
    target_stats: ChannelStats,
    device: torch.device,
) -> torch.Tensor:
    source_mean = torch.as_tensor(source_stats.mean, dtype=x.dtype, device=device).view(1, 1, -1, 1, 1)
    source_std = torch.as_tensor(np.maximum(source_stats.std, 1e-6), dtype=x.dtype, device=device).view(1, 1, -1, 1, 1)
    target_mean = torch.as_tensor(target_stats.mean, dtype=x.dtype, device=device).view(1, 1, -1, 1, 1)
    target_std = torch.as_tensor(np.maximum(target_stats.std, 1e-6), dtype=x.dtype, device=device).view(1, 1, -1, 1, 1)
    raw = x * source_std + source_mean
    return (raw - target_mean) / target_std


def normalized_future_for_risk(
    future_raw: torch.Tensor,
    risk_ckpt: Dict[str, Any],
    device: torch.device,
    zero: bool = False,
) -> torch.Tensor:
    if zero:
        return torch.zeros_like(future_raw)
    mean = torch.as_tensor(risk_ckpt["proxy_stats_mean"], dtype=future_raw.dtype, device=device).view(1, 1, -1, 1, 1)
    std = torch.as_tensor(np.maximum(risk_ckpt["proxy_stats_std"], 1e-6), dtype=future_raw.dtype, device=device).view(1, 1, -1, 1, 1)
    return (future_raw - mean) / std


def parse_risk_mode(mode: str) -> tuple[str, Optional[str]]:
    mode = str(mode)
    if mode in {"zero_proxy", "predicted_proxy", "true_proxy"}:
        return mode, None
    if mode == "predicted_proxy_risk":
        return "predicted_proxy", "cooling_mul"
    if mode == "true_proxy_risk":
        return "true_proxy", "cooling_mul"
    for source in ("predicted_proxy", "true_proxy"):
        prefix = f"{source}_"
        if mode.startswith(prefix):
            return source, mode[len(prefix) :]
    raise ValueError(
        f"Unsupported mode {mode!r}. Use zero_proxy, predicted_proxy, true_proxy, "
        "or source_strategy names such as predicted_proxy_warming_soft_0.5."
    )


def parse_strategy_params(
    strategy: str,
    default_alpha: float,
    default_threshold: Optional[float],
    default_keep_factor: float,
) -> tuple[str, float, float, float]:
    strategy = str(strategy).lower()
    threshold = 0.5 if default_threshold is None else float(default_threshold)
    keep_factor = float(default_keep_factor)
    alpha = float(default_alpha)
    if strategy.startswith("warming_soft_"):
        alpha = float(strategy.rsplit("_", 1)[1])
        return "warming_soft", alpha, threshold, keep_factor
    if strategy == "warming_soft":
        return "warming_soft", alpha, threshold, keep_factor
    if strategy.startswith("warming_hard_"):
        parts = strategy.split("_")
        if len(parts) >= 4:
            threshold = float(parts[2])
            keep_factor = float(parts[3])
        return "warming_hard", alpha, threshold, keep_factor
    if strategy in {"warming_hard", "cooling_mul", "cooling_only"}:
        return strategy, alpha, threshold, keep_factor
    raise ValueError(
        f"Unsupported risk strategy {strategy!r}. Expected cooling_mul, cooling_only, "
        "warming_soft[_alpha], or warming_hard[_threshold_keepfactor]."
    )


@torch.no_grad()
def risk_multiplier(
    risk_model: CoolingRiskPredictor,
    risk_ckpt: Dict[str, Any],
    x_proxy: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    future_raw: torch.Tensor,
    proxy_stats: ChannelStats,
    risk_stats: ChannelStats,
    device: torch.device,
    amp: bool,
    strategy: str,
    warming_suppression: float,
    hard_threshold: Optional[float],
    hard_keep_factor: float,
    min_multiplier: float,
) -> torch.Tensor:
    future_mode = str(risk_ckpt.get("future_proxy_mode", "none")).lower()
    x_risk = renormalize_x(x_proxy, proxy_stats, risk_stats, device)
    context = context_time(batch, device)
    if future_mode not in {"none", "history_only", "off"}:
        context["future_proxy"] = normalized_future_for_risk(future_raw, risk_ckpt, device)
    with torch.amp.autocast("cuda", enabled=amp):
        logits = risk_model(x_risk, context)
    prob = torch.sigmoid(logits.float())
    cooling = prob[:, :, 0:1]
    warming = prob[:, :, 1:2] if prob.shape[2] > 1 else torch.zeros_like(cooling)
    strategy_name, alpha, threshold, keep_factor = parse_strategy_params(
        strategy,
        warming_suppression,
        hard_threshold,
        hard_keep_factor,
    )
    if strategy_name == "cooling_mul":
        multiplier = cooling * (1.0 - alpha * warming).clamp(0.0, 1.0)
    elif strategy_name == "cooling_only":
        multiplier = cooling
    elif strategy_name == "warming_soft":
        multiplier = 1.0 - alpha * warming
    elif strategy_name == "warming_hard":
        multiplier = torch.where(warming >= threshold, torch.full_like(warming, keep_factor), torch.ones_like(warming))
    else:
        raise ValueError(f"Unsupported risk strategy: {strategy}")
    return multiplier.clamp(float(min_multiplier), 1.0)


def evaluate(
    *,
    sst_model: torch.nn.Module,
    proxy_model: torch.nn.Module,
    risk_model: CoolingRiskPredictor,
    loader: DataLoader,
    device: torch.device,
    modes: Sequence[str],
    pred_len: int,
    proxy_target_indices: Sequence[int],
    proxy_channel_names: Sequence[str],
    proxy_stats: ChannelStats,
    proxy_input_stats: ChannelStats,
    risk_stats: ChannelStats,
    risk_ckpt: Dict[str, Any],
    sst_stats: ChannelStats,
    loss_params: Dict[str, Any],
    threshold: float,
    max_batches: Optional[int],
    amp: bool,
    warming_suppression: float,
    hard_threshold: Optional[float],
    hard_keep_factor: float,
    min_multiplier: float,
) -> Dict[str, Any]:
    totals = {
        mode: {
            "loss": 0.0,
            "batches": 0.0,
            "overall": init_acc(),
            "by_event": {event_type: init_acc() for event_type in EVENT_TYPES},
            "by_lead_event": {(lead + 1, event_type): init_acc() for lead in range(pred_len) for event_type in EVENT_TYPES},
            "risk_sum": 0.0,
            "risk_count": 0.0,
        }
        for mode in modes
    }
    sst_model.eval()
    proxy_model.eval()
    risk_model.eval()
    proxy_mean = torch.as_tensor(proxy_stats.mean, dtype=torch.float32)
    proxy_std = torch.as_tensor(np.maximum(proxy_stats.std, 1e-6), dtype=torch.float32)
    proxy_input_mean = torch.as_tensor(proxy_input_stats.mean, dtype=torch.float32)
    proxy_input_std = torch.as_tensor(np.maximum(proxy_input_stats.std, 1e-6), dtype=torch.float32)

    for batch_idx, batch in enumerate(tqdm(loader, desc="evaluate SST with cooling risk")):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x_proxy = batch["x"].to(device, non_blocking=True)
        x_sst = sst_input_from_proxy_batch(
            x_proxy,
            proxy_channel_names,
            proxy_input_mean,
            proxy_input_std,
            float(sst_stats.mean[0]),
            float(sst_stats.std[0]),
        )
        y = batch["y"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        last_sst = batch["last_sst"].to(device, non_blocking=True)
        real_future = batch["future_forcing"].to(device, non_blocking=True)
        predicted_future = predicted_future_proxy(
            proxy_model,
            batch,
            device,
            proxy_mean,
            proxy_std,
            pred_len,
            proxy_target_indices,
            amp=amp,
        )

        for mode in modes:
            source_mode, strategy = parse_risk_mode(mode)
            if source_mode == "zero_proxy":
                future = torch.zeros_like(real_future)
                gate_multiplier = None
            elif source_mode == "predicted_proxy":
                future = predicted_future
                gate_multiplier = None
            elif source_mode == "true_proxy":
                future = real_future
                gate_multiplier = None
            else:
                raise ValueError(f"Unsupported source mode: {source_mode}")
            if strategy is not None:
                gate_multiplier = risk_multiplier(
                    risk_model,
                    risk_ckpt,
                    x_proxy,
                    batch,
                    future,
                    proxy_input_stats,
                    risk_stats,
                    device,
                    amp,
                    strategy,
                    warming_suppression,
                    hard_threshold,
                    hard_keep_factor,
                    min_multiplier,
                )

            context = batch_context_with_future(batch, future, device)
            if gate_multiplier is not None:
                context["cooling_risk"] = gate_multiplier.to(device=device, dtype=future.dtype)
                valid_risk = mask > 0
                totals[mode]["risk_sum"] += float(gate_multiplier[valid_risk].sum().detach().cpu())
                totals[mode]["risk_count"] += float(valid_risk.sum().detach().cpu())

            with torch.amp.autocast("cuda", enabled=amp):
                out = sst_model(x_sst, last_sst=last_sst, batch_context=context)
            pred = out["pred"] if isinstance(out, dict) else out
            loss = make_loss(pred, y, mask, last_sst=last_sst, **loss_params)
            totals[mode]["loss"] += float(loss.detach().cpu())
            totals[mode]["batches"] += 1.0

            pred_metric, y_metric, last_metric = restore_sst_for_metrics(batch, pred, y, last_sst, device)
            err = pred_metric - y_metric
            true_tendency = y_metric - last_metric[:, None]
            pred_tendency = pred_metric - last_metric[:, None]
            valid = mask > 0
            err_np = err.detach().float().cpu().numpy()
            true_np = true_tendency.detach().float().cpu().numpy()
            pred_tend_np = pred_tendency.detach().float().cpu().numpy()
            valid_np = valid.detach().cpu().numpy()
            update_acc(totals[mode]["overall"], err_np[valid_np], true_np[valid_np], pred_tend_np[valid_np])
            for event_type in EVENT_TYPES:
                region = event_region(event_type, valid_np, true_np, threshold)
                update_acc(totals[mode]["by_event"][event_type], err_np[region], true_np[region], pred_tend_np[region])
                for lead_idx in range(pred_len):
                    lead_region = region[:, lead_idx]
                    update_acc(
                        totals[mode]["by_lead_event"][(lead_idx + 1, event_type)],
                        err_np[:, lead_idx][lead_region],
                        true_np[:, lead_idx][lead_region],
                        pred_tend_np[:, lead_idx][lead_region],
                    )

    results: Dict[str, Any] = {}
    for mode in modes:
        total_sse = totals[mode]["overall"]["sse"]
        results[mode] = {
            "loss": totals[mode]["loss"] / max(totals[mode]["batches"], 1.0),
            "risk_mean": totals[mode]["risk_sum"] / totals[mode]["risk_count"] if totals[mode]["risk_count"] > 0 else float("nan"),
            "overall": finalize_acc(totals[mode]["overall"]),
            "by_event": {event_type: finalize_acc(acc, total_sse) for event_type, acc in totals[mode]["by_event"].items()},
            "by_lead_event": {
                f"day{lead}/{event_type}": finalize_acc(acc, total_sse)
                for (lead, event_type), acc in totals[mode]["by_lead_event"].items()
            },
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sst-config", required=True)
    parser.add_argument("--sst-checkpoint", required=True)
    parser.add_argument("--proxy-config", required=True)
    parser.add_argument("--proxy-checkpoint", required=True)
    parser.add_argument("--risk-config", required=True)
    parser.add_argument("--risk-checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--warming-suppression", type=float, default=1.0)
    parser.add_argument("--hard-risk-threshold", type=float, default=None)
    parser.add_argument("--hard-keep-factor", type=float, default=0.5)
    parser.add_argument("--min-gate-multiplier", type=float, default=0.0)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=[
            "zero_proxy",
            "predicted_proxy",
            "predicted_proxy_cooling_mul",
            "predicted_proxy_warming_soft_0.3",
            "predicted_proxy_warming_soft_0.5",
            "predicted_proxy_warming_soft_0.7",
            "predicted_proxy_warming_hard_0.5_0.5",
            "true_proxy",
            "true_proxy_warming_soft_0.5",
        ],
    )
    args = parser.parse_args()

    out_dir = ensure_dir(args.output)
    device = default_device()
    amp_enabled = bool(args.amp and torch.cuda.is_available())

    sst_cfg = load_config(args.sst_config)
    sst_ckpt = load_checkpoint(args.sst_checkpoint)
    sst_channel_names = sst_ckpt.get("channel_names", build_channel_names(sst_cfg))
    sst_stats = ChannelStats(
        mean=np.asarray(sst_ckpt["stats_mean"], dtype=np.float32),
        std=np.asarray(sst_ckpt["stats_std"], dtype=np.float32),
    )
    attach_runtime_channel_stats(sst_cfg, sst_channel_names, sst_stats)
    sst_model = build_model(sst_cfg, sst_channel_names).to(device)
    sst_model.load_state_dict(sst_ckpt["model"])

    proxy_cfg = load_config(args.proxy_config)
    proxy_ckpt = load_checkpoint(args.proxy_checkpoint)
    proxy_channel_names = proxy_ckpt.get("channel_names", build_channel_names(proxy_cfg))
    proxy_names = proxy_ckpt.get("proxy_names", proxy_cfg["data"].get("return_future_wind_proxy_channels", []))
    proxy_input_stats = ChannelStats(
        mean=np.asarray(proxy_ckpt["input_stats_mean"], dtype=np.float32),
        std=np.asarray(proxy_ckpt["input_stats_std"], dtype=np.float32),
    )
    proxy_stats = ChannelStats(
        mean=np.asarray(proxy_ckpt["proxy_stats_mean"], dtype=np.float32),
        std=np.asarray(proxy_ckpt["proxy_stats_std"], dtype=np.float32),
    )
    proxy_model = build_proxy_predictor(proxy_cfg, proxy_ckpt, proxy_channel_names, proxy_names).to(device)
    proxy_model.load_state_dict(proxy_ckpt["model"])
    target_leads = proxy_ckpt.get("target_leads", proxy_cfg.get("model", {}).get("future_proxy_predictor", {}).get("target_leads", [1, 2, 3, 4, 5]))
    proxy_target_indices = [int(lead) - 1 for lead in target_leads]

    risk_cfg = load_config(args.risk_config)
    risk_ckpt = load_checkpoint(args.risk_checkpoint)
    risk_stats = ChannelStats(
        mean=np.asarray(risk_ckpt["stats_mean"], dtype=np.float32),
        std=np.asarray(risk_ckpt["stats_std"], dtype=np.float32),
    )
    risk_model = build_risk_model(risk_cfg, risk_ckpt, device)

    sst_proxy_names = list(sst_cfg["data"].get("return_future_wind_proxy_channels", []))
    if list(proxy_names) != sst_proxy_names:
        raise ValueError(f"Proxy channels must match SST config: proxy={proxy_names}, sst={sst_proxy_names}")

    dataset = NetCDFSequenceDataset(proxy_cfg["data"], args.split, proxy_channel_names, stats=proxy_input_stats)
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(proxy_cfg["data"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(proxy_cfg["data"].get("num_workers", 0)) > 0,
    )

    results = evaluate(
        sst_model=sst_model,
        proxy_model=proxy_model,
        risk_model=risk_model,
        loader=loader,
        device=device,
        modes=args.modes,
        pred_len=int(sst_cfg["data"]["pred_len"]),
        proxy_target_indices=proxy_target_indices,
        proxy_channel_names=proxy_channel_names,
        proxy_stats=proxy_stats,
        proxy_input_stats=proxy_input_stats,
        risk_stats=risk_stats,
        risk_ckpt=risk_ckpt,
        sst_stats=sst_stats,
        loss_params=loss_kwargs(sst_cfg),
        threshold=float(args.threshold),
        max_batches=args.max_batches,
        amp=amp_enabled,
        warming_suppression=float(args.warming_suppression),
        hard_threshold=args.hard_risk_threshold,
        hard_keep_factor=float(args.hard_keep_factor),
        min_multiplier=float(args.min_gate_multiplier),
    )

    payload = {
        "split": args.split,
        "threshold": float(args.threshold),
        "warming_suppression": float(args.warming_suppression),
        "hard_risk_threshold": args.hard_risk_threshold,
        "hard_keep_factor": float(args.hard_keep_factor),
        "min_gate_multiplier": float(args.min_gate_multiplier),
        "sst_config": args.sst_config,
        "sst_checkpoint": args.sst_checkpoint,
        "proxy_config": args.proxy_config,
        "proxy_checkpoint": args.proxy_checkpoint,
        "risk_config": args.risk_config,
        "risk_checkpoint": args.risk_checkpoint,
        "modes": list(args.modes),
        "results": results,
    }
    with open(out_dir / "risk_gated_sst_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    summary_rows = []
    lead_rows = []
    for mode, metrics in results.items():
        summary_rows.append({"mode": mode, "event_type": "overall", "loss": metrics["loss"], "risk_mean": metrics["risk_mean"], **metrics["overall"]})
        for event_type, vals in metrics["by_event"].items():
            summary_rows.append({"mode": mode, "event_type": event_type, "loss": metrics["loss"], "risk_mean": metrics["risk_mean"], **vals})
        for key, vals in metrics["by_lead_event"].items():
            lead, event_type = key.split("/", 1)
            lead_rows.append({"mode": mode, "lead_day": int(lead.replace("day", "")), "event_type": event_type, **vals})
    write_csv(out_dir / "summary_by_mode_event.csv", summary_rows)
    write_csv(out_dir / "lead_by_mode_event.csv", lead_rows)

    print()
    print("========== SST WITH COOLING-RISK GATE ==========")
    print(f"split: {args.split}")
    print(f"output: {out_dir}")
    for mode in args.modes:
        metrics = results[mode]
        overall = metrics["overall"]
        strong = metrics["by_event"]["strong_abs"]
        warming = metrics["by_event"]["strong_warming"]
        cooling = metrics["by_event"]["strong_cooling"]
        day7 = metrics["by_lead_event"]["day7/all"]
        print(
            f"{mode}: loss={metrics['loss']:.4f} overall={overall['rmse_C']:.4f} "
            f"day7={day7['rmse_C']:.4f} strong={strong['rmse_C']:.4f} "
            f"warming={warming['rmse_C']:.4f} cooling={cooling['rmse_C']:.4f} "
            f"strong_amp={strong['amp_ratio']:.3f} risk_mean={metrics['risk_mean']:.3f}"
        )
    print("================================================")


if __name__ == "__main__":
    main()

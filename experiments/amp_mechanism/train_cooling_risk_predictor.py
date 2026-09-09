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
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.amp_mechanism.cooling_risk_model import CoolingRiskPredictor  # noqa: E402
from experiments.amp_mechanism.train_future_proxy_predictor import _load_checkpoint, _load_or_compute_channel_stats  # noqa: E402
from scripts.evaluate_sst_with_predicted_proxy import build_proxy_predictor, predicted_future_proxy  # noqa: E402
from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names  # noqa: E402
from src.stv.utils import default_device, ensure_dir, load_config, save_checkpoint, set_seed  # noqa: E402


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


def load_proxy_bundle(config_path: Optional[str], checkpoint_path: Optional[str], device: torch.device) -> Optional[Dict[str, Any]]:
    if not config_path and not checkpoint_path:
        return None
    if not config_path or not checkpoint_path:
        raise ValueError("--proxy-config and --proxy-checkpoint must be provided together, or both omitted.")
    cfg = load_config(config_path)
    ckpt = _load_checkpoint(checkpoint_path)
    channel_names = ckpt.get("channel_names", build_channel_names(cfg))
    proxy_names = ckpt.get("proxy_names", cfg["data"].get("return_future_wind_proxy_channels", []))
    target_leads = ckpt.get("target_leads", cfg.get("model", {}).get("future_proxy_predictor", {}).get("target_leads", [1, 2, 3, 4, 5]))
    model = build_proxy_predictor(cfg, ckpt, channel_names, proxy_names).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return {
        "config": cfg,
        "model": model,
        "channel_names": list(channel_names),
        "proxy_names": list(proxy_names),
        "target_indices": [int(lead) - 1 for lead in target_leads],
        "input_stats": ChannelStats(
            mean=np.asarray(ckpt["input_stats_mean"], dtype=np.float32),
            std=np.asarray(ckpt["input_stats_std"], dtype=np.float32),
        ),
        "proxy_stats": ChannelStats(
            mean=np.asarray(ckpt["proxy_stats_mean"], dtype=np.float32),
            std=np.asarray(ckpt["proxy_stats_std"], dtype=np.float32),
        ),
    }


def target_tendency(batch: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    y = batch["y"].to(device, non_blocking=True)
    last = batch["last_sst"].to(device, non_blocking=True)
    if last.ndim == 3:
        last = last[:, None]
    if "target_climatology" in batch and "last_sst_climatology" in batch:
        y = y + batch["target_climatology"].to(device, non_blocking=True)
        last = last + batch["last_sst_climatology"].to(device, non_blocking=True)
    return y - last[:, None]


def base_context(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: batch[key].to(device, non_blocking=True) for key in TIME_KEYS if key in batch}


def future_proxy_context(
    *,
    batch: Dict[str, torch.Tensor],
    mode: str,
    proxy_bundle: Optional[Dict[str, Any]],
    pred_len: int,
    device: torch.device,
    amp: bool,
) -> Optional[torch.Tensor]:
    mode = str(mode).lower()
    if mode in {"none", "history_only", "off"}:
        return None
    if proxy_bundle is None:
        raise ValueError(f"future_proxy_mode={mode!r} requires a proxy checkpoint for proxy stats.")

    proxy_stats = proxy_bundle["proxy_stats"]
    mean = torch.as_tensor(proxy_stats.mean, dtype=torch.float32)
    std = torch.as_tensor(np.maximum(proxy_stats.std, 1e-6), dtype=torch.float32)
    if mode in {"true", "oracle", "true_proxy"}:
        raw = batch["future_forcing"].to(device, non_blocking=True)
    elif mode in {"predicted", "predicted_proxy"}:
        with torch.no_grad():
            raw = predicted_future_proxy(
                proxy_bundle["model"],
                batch,
                device,
                mean,
                std,
                pred_len,
                proxy_bundle["target_indices"],
                amp=amp,
            )
    elif mode in {"zero", "zero_proxy"}:
        channels = len(proxy_bundle["proxy_names"])
        b = batch["x"].shape[0]
        h = batch["x"].shape[-2]
        w = batch["x"].shape[-1]
        return torch.zeros((b, pred_len, channels, h, w), dtype=batch["x"].dtype, device=device)
    else:
        raise ValueError(f"Unsupported future_proxy_mode: {mode}")

    mean_t = mean[None, None, :, None, None].to(device=device, dtype=raw.dtype)
    std_t = std[None, None, :, None, None].to(device=device, dtype=raw.dtype)
    return (raw - mean_t) / std_t


def risk_targets(batch: Dict[str, torch.Tensor], threshold: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tendency = target_tendency(batch, device)
    mask = batch["mask"].to(device, non_blocking=True)
    cooling = (tendency <= -float(threshold)).to(dtype=tendency.dtype)
    warming = (tendency >= float(threshold)).to(dtype=tendency.dtype)
    return cooling, warming, mask, tendency


def lead_weight_map(cfg: Dict[str, Any], pred_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    raw = cfg.get("lead_weights", {})
    values = []
    for lead in range(1, pred_len + 1):
        values.append(float(raw.get(str(lead), raw.get(lead, 1.0))))
    return torch.as_tensor(values, dtype=dtype, device=device).view(1, pred_len, 1, 1, 1)


def weighted_bce(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    finite = torch.isfinite(loss) & torch.isfinite(weight) & (valid > 0)
    weight = torch.where(finite, weight, torch.zeros_like(weight))
    loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)
    denom = weight.sum().clamp_min(1.0)
    return (loss * weight).sum() / denom


def risk_loss(
    logits: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    threshold: float,
    loss_cfg: Dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    cooling, warming, mask, _ = risk_targets(batch, threshold, device)
    valid = mask.to(dtype=logits.dtype)
    lead_weight = lead_weight_map(loss_cfg, logits.shape[1], device, logits.dtype)
    base_weight = valid * lead_weight

    cooling_target = cooling.to(dtype=logits.dtype)
    warming_target = warming.to(dtype=logits.dtype)
    cooling_weight = base_weight * (
        1.0
        + float(loss_cfg.get("cooling_pos_weight", 4.0)) * cooling_target
        + float(loss_cfg.get("warming_as_cooling_fp_weight", 3.0)) * warming_target
    )
    warming_weight = base_weight * (
        1.0
        + float(loss_cfg.get("warming_pos_weight", 2.0)) * warming_target
        + float(loss_cfg.get("cooling_as_warming_fp_weight", 1.0)) * cooling_target
    )
    loss = weighted_bce(logits[:, :, 0:1], cooling_target, valid, cooling_weight)
    if logits.shape[2] > 1 and float(loss_cfg.get("warming_loss_weight", 0.5)) > 0:
        loss = loss + float(loss_cfg.get("warming_loss_weight", 0.5)) * weighted_bce(
            logits[:, :, 1:2],
            warming_target,
            valid,
            warming_weight,
        )
    return loss


def event_mask(event_type: str, valid: np.ndarray, tendency: np.ndarray, threshold: float) -> np.ndarray:
    if event_type == "all":
        return valid
    if event_type == "strong_abs":
        return valid & (np.abs(tendency) >= threshold)
    if event_type == "strong_warming":
        return valid & (tendency >= threshold)
    if event_type == "strong_cooling":
        return valid & (tendency <= -threshold)
    raise ValueError(f"Unsupported event type: {event_type}")


def init_metric(thresholds: Sequence[float]) -> Dict[str, float]:
    acc = {
        "count": 0.0,
        "cool_prob_sum": 0.0,
        "warm_prob_sum": 0.0,
        "cool_target_sum": 0.0,
        "warm_target_sum": 0.0,
    }
    for thr in thresholds:
        key = f"{thr:g}"
        acc[f"cool_pred_{key}"] = 0.0
        acc[f"cool_tp_{key}"] = 0.0
        acc[f"cool_fp_{key}"] = 0.0
        acc[f"cool_fp_on_warming_{key}"] = 0.0
        acc[f"warm_pred_{key}"] = 0.0
        acc[f"warm_tp_{key}"] = 0.0
        acc[f"warm_fp_on_cooling_{key}"] = 0.0
    return acc


def update_metric(
    acc: Dict[str, float],
    cool_prob: np.ndarray,
    warm_prob: np.ndarray,
    cool_target: np.ndarray,
    warm_target: np.ndarray,
    thresholds: Sequence[float],
) -> None:
    if cool_prob.size == 0:
        return
    cool_prob = np.asarray(cool_prob, dtype=np.float64)
    warm_prob = np.asarray(warm_prob, dtype=np.float64)
    cool_target = np.asarray(cool_target, dtype=bool)
    warm_target = np.asarray(warm_target, dtype=bool)
    acc["count"] += float(cool_prob.size)
    acc["cool_prob_sum"] += float(cool_prob.sum())
    acc["warm_prob_sum"] += float(warm_prob.sum())
    acc["cool_target_sum"] += float(cool_target.sum())
    acc["warm_target_sum"] += float(warm_target.sum())
    for thr in thresholds:
        key = f"{thr:g}"
        cool_pred = cool_prob >= float(thr)
        warm_pred = warm_prob >= float(thr)
        acc[f"cool_pred_{key}"] += float(cool_pred.sum())
        acc[f"cool_tp_{key}"] += float((cool_pred & cool_target).sum())
        acc[f"cool_fp_{key}"] += float((cool_pred & ~cool_target).sum())
        acc[f"cool_fp_on_warming_{key}"] += float((cool_pred & warm_target).sum())
        acc[f"warm_pred_{key}"] += float(warm_pred.sum())
        acc[f"warm_tp_{key}"] += float((warm_pred & warm_target).sum())
        acc[f"warm_fp_on_cooling_{key}"] += float((warm_pred & cool_target).sum())


def finalize_metric(acc: Dict[str, float], thresholds: Sequence[float]) -> Dict[str, float]:
    count = acc["count"]
    cool_pos = acc["cool_target_sum"]
    warm_pos = acc["warm_target_sum"]
    out = {
        "count": count,
        "cool_prob_mean": acc["cool_prob_sum"] / count if count > 0 else float("nan"),
        "warm_prob_mean": acc["warm_prob_sum"] / count if count > 0 else float("nan"),
        "cool_target_rate": cool_pos / count if count > 0 else float("nan"),
        "warm_target_rate": warm_pos / count if count > 0 else float("nan"),
    }
    for thr in thresholds:
        key = f"{thr:g}"
        cool_pred = acc[f"cool_pred_{key}"]
        warm_pred = acc[f"warm_pred_{key}"]
        out[f"cool_precision_at_{key}"] = acc[f"cool_tp_{key}"] / cool_pred if cool_pred > 0 else float("nan")
        out[f"cool_recall_at_{key}"] = acc[f"cool_tp_{key}"] / cool_pos if cool_pos > 0 else float("nan")
        out[f"cool_pred_rate_at_{key}"] = cool_pred / count if count > 0 else float("nan")
        out[f"cool_fp_on_warming_rate_at_{key}"] = acc[f"cool_fp_on_warming_{key}"] / warm_pos if warm_pos > 0 else float("nan")
        out[f"warm_precision_at_{key}"] = acc[f"warm_tp_{key}"] / warm_pred if warm_pred > 0 else float("nan")
        out[f"warm_recall_at_{key}"] = acc[f"warm_tp_{key}"] / warm_pos if warm_pos > 0 else float("nan")
        out[f"warm_fp_on_cooling_rate_at_{key}"] = acc[f"warm_fp_on_cooling_{key}"] / cool_pos if cool_pos > 0 else float("nan")
    return out


def forward_context(
    batch: Dict[str, torch.Tensor],
    mode: str,
    proxy_bundle: Optional[Dict[str, Any]],
    pred_len: int,
    device: torch.device,
    amp: bool,
) -> Dict[str, torch.Tensor]:
    context = base_context(batch, device)
    future = future_proxy_context(
        batch=batch,
        mode=mode,
        proxy_bundle=proxy_bundle,
        pred_len=pred_len,
        device=device,
        amp=amp,
    )
    if future is not None:
        context["future_proxy"] = future
    return context


def train_one_epoch(
    model: CoolingRiskPredictor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    proxy_bundle: Optional[Dict[str, Any]],
    device: torch.device,
    future_proxy_mode: str,
    threshold: float,
    loss_cfg: Dict[str, Any],
    grad_clip: float,
    amp: bool,
    desc: str,
) -> Dict[str, float]:
    model.train()
    total = 0.0
    n = 0
    for batch in tqdm(loader, desc=desc, leave=False):
        x = batch["x"].to(device, non_blocking=True)
        context = forward_context(batch, future_proxy_mode, proxy_bundle, model.pred_len, device, amp)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(x, context)
            loss = risk_loss(logits, batch, threshold, loss_cfg, device)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite cooling-risk loss detected.")
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.detach().cpu())
        n += 1
    return {"loss": total / max(n, 1)}


@torch.no_grad()
def evaluate(
    model: CoolingRiskPredictor,
    loader: DataLoader,
    proxy_bundle: Optional[Dict[str, Any]],
    device: torch.device,
    future_proxy_mode: str,
    threshold: float,
    loss_cfg: Dict[str, Any],
    risk_thresholds: Sequence[float],
    amp: bool,
    split: str,
) -> Dict[str, Any]:
    model.eval()
    total = 0.0
    n = 0
    by_event = {event_type: init_metric(risk_thresholds) for event_type in EVENT_TYPES}
    by_lead_event = {
        (lead + 1, event_type): init_metric(risk_thresholds)
        for lead in range(model.pred_len)
        for event_type in EVENT_TYPES
    }
    for batch in tqdm(loader, desc=f"cooling-risk eval {split}", leave=False):
        x = batch["x"].to(device, non_blocking=True)
        context = forward_context(batch, future_proxy_mode, proxy_bundle, model.pred_len, device, amp)
        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(x, context)
            loss = risk_loss(logits, batch, threshold, loss_cfg, device)
        total += float(loss.detach().cpu())
        n += 1
        probs = torch.sigmoid(logits.float())
        cooling, warming, mask, tendency = risk_targets(batch, threshold, device)

        cool_np = probs[:, :, 0].detach().cpu().numpy()
        warm_np = probs[:, :, 1].detach().cpu().numpy() if probs.shape[2] > 1 else np.zeros_like(cool_np)
        cool_target_np = cooling[:, :, 0].detach().cpu().numpy() > 0
        warm_target_np = warming[:, :, 0].detach().cpu().numpy() > 0
        valid_np = mask[:, :, 0].detach().cpu().numpy() > 0
        tendency_np = tendency[:, :, 0].detach().cpu().numpy()

        for event_type in EVENT_TYPES:
            region = event_mask(event_type, valid_np, tendency_np, threshold)
            update_metric(
                by_event[event_type],
                cool_np[region],
                warm_np[region],
                cool_target_np[region],
                warm_target_np[region],
                risk_thresholds,
            )
            for lead_idx in range(model.pred_len):
                lead_region = region[:, lead_idx]
                update_metric(
                    by_lead_event[(lead_idx + 1, event_type)],
                    cool_np[:, lead_idx][lead_region],
                    warm_np[:, lead_idx][lead_region],
                    cool_target_np[:, lead_idx][lead_region],
                    warm_target_np[:, lead_idx][lead_region],
                    risk_thresholds,
                )

    return {
        "split": split,
        "loss": total / max(n, 1),
        "by_event": {event_type: finalize_metric(acc, risk_thresholds) for event_type, acc in by_event.items()},
        "by_lead_event": {
            f"day{lead}/{event_type}": finalize_metric(acc, risk_thresholds)
            for (lead, event_type), acc in by_lead_event.items()
        },
    }


def build_model_from_config(cfg: Dict[str, Any], channel_names: Sequence[str], proxy_bundle: Optional[Dict[str, Any]]) -> CoolingRiskPredictor:
    data_cfg = cfg["data"]
    model_cfg = cfg.get("model", {}).get("cooling_risk", {})
    future_proxy_mode = str(model_cfg.get("future_proxy_mode", "none")).lower()
    future_channels = len(proxy_bundle["proxy_names"]) if proxy_bundle is not None and future_proxy_mode not in {"none", "history_only", "off"} else 0
    return CoolingRiskPredictor(
        in_channels=len(channel_names),
        pred_len=int(data_cfg["pred_len"]),
        out_channels=int(model_cfg.get("out_channels", 2)),
        base_dim=int(model_cfg.get("base_dim", 24)),
        head_hidden_dim=int(model_cfg.get("head_hidden_dim", 48)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        temporal_modes=list(model_cfg.get("temporal_modes", ["mean_last", "convgru", "convgru"])),
        use_coord_channels=bool(model_cfg.get("use_coord_channels", True)),
        use_time_context=bool(model_cfg.get("use_time_context", True)),
        future_proxy_channels=future_channels,
        future_proxy_hidden_dim=int(model_cfg.get("future_proxy_hidden_dim", 16)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--proxy-config", default=None)
    parser.add_argument("--proxy-checkpoint", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    out_dir = ensure_dir(cfg["output_dir"])
    device = default_device()
    amp_enabled = bool(cfg["training"].get("amp", True)) and torch.cuda.is_available()

    proxy_bundle = load_proxy_bundle(args.proxy_config, args.proxy_checkpoint, device)
    if proxy_bundle is not None and bool(cfg["data"].get("use_proxy_input_stats", True)):
        channel_names = list(proxy_bundle["channel_names"])
        input_stats = proxy_bundle["input_stats"]
        print("Using proxy predictor input stats for cooling-risk dataset.")
    else:
        channel_names = build_channel_names(cfg)
        input_stats = _load_or_compute_channel_stats(cfg, channel_names, out_dir)

    train_ds = NetCDFSequenceDataset(cfg["data"], "train", channel_names, stats=input_stats)
    val_ds = NetCDFSequenceDataset(cfg["data"], "val", channel_names, stats=input_stats)
    test_ds = NetCDFSequenceDataset(cfg["data"], "test", channel_names, stats=input_stats)
    batch_size = int(cfg["training"].get("batch_size", 4))
    num_workers = int(cfg["data"].get("num_workers", 0))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    model_cfg = cfg.get("model", {}).get("cooling_risk", {})
    future_proxy_mode = str(model_cfg.get("future_proxy_mode", "none")).lower()
    model = build_model_from_config(cfg, channel_names, proxy_bundle).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"].get("lr", 2e-4)),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    print(f"Train samples: {len(train_ds)}")
    print(f"Val samples: {len(val_ds)}")
    print(f"Test samples: {len(test_ds)}")
    print(f"Cooling-risk future_proxy_mode={future_proxy_mode}")
    if proxy_bundle is not None:
        print(f"Proxy channels: {proxy_bundle['proxy_names']}")

    best = float("inf")
    bad_epochs = 0
    start_epoch = 1
    resume_path = args.resume or cfg["training"].get("resume")
    if resume_path:
        ckpt = _load_checkpoint(resume_path)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        best = float(ckpt.get("best", best))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch}. best={best:.6f} bad_epochs={bad_epochs}")
    elif args.init_from:
        ckpt = _load_checkpoint(args.init_from)
        model.load_state_dict(ckpt["model"])
        print(f"Initialized cooling-risk model from {args.init_from}")

    threshold = float(cfg["training"].get("risk_threshold", 0.5))
    loss_cfg = cfg["training"].get("risk_loss", {})
    risk_thresholds = [float(v) for v in cfg["training"].get("risk_eval_thresholds", [0.3, 0.5, 0.7])]
    total_epochs = int(cfg["training"].get("epochs", 20))
    patience = int(cfg["training"].get("early_stopping_patience", 5))
    grad_clip = float(cfg["training"].get("grad_clip", 1.0))

    for epoch in range(start_epoch, total_epochs + 1):
        print(f"Starting epoch {epoch}/{total_epochs}")
        tr = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            proxy_bundle,
            device,
            future_proxy_mode,
            threshold,
            loss_cfg,
            grad_clip,
            amp_enabled,
            desc=f"cooling-risk train epoch {epoch}/{total_epochs}",
        )
        va = evaluate(
            model,
            val_loader,
            proxy_bundle,
            device,
            future_proxy_mode,
            threshold,
            loss_cfg,
            risk_thresholds,
            amp_enabled,
            split="val",
        )
        val_loss = float(va["loss"])
        all_metrics = va["by_event"]["all"]
        cooling_metrics = va["by_event"]["strong_cooling"]
        warming_metrics = va["by_event"]["strong_warming"]
        print(
            f"epoch={epoch:03d}/{total_epochs:03d} train_loss={tr['loss']:.6f} val_loss={val_loss:.6f} "
            f"all_cool_prob={all_metrics['cool_prob_mean']:.3f} "
            f"cooling_prob={cooling_metrics['cool_prob_mean']:.3f} "
            f"warming_cool_prob={warming_metrics['cool_prob_mean']:.3f}"
        )

        improved = val_loss < best
        if improved:
            best = val_loss
            bad_epochs = 0
        else:
            bad_epochs += 1
        payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": cfg,
            "channel_names": list(channel_names),
            "stats_mean": input_stats.mean.tolist(),
            "stats_std": input_stats.std.tolist(),
            "proxy_names": [] if proxy_bundle is None else proxy_bundle["proxy_names"],
            "future_proxy_mode": future_proxy_mode,
            "val": va,
            "best": best,
            "bad_epochs": bad_epochs,
        }
        if proxy_bundle is not None:
            payload["proxy_stats_mean"] = proxy_bundle["proxy_stats"].mean.tolist()
            payload["proxy_stats_std"] = proxy_bundle["proxy_stats"].std.tolist()
            payload["target_indices"] = proxy_bundle["target_indices"]
        if improved:
            save_checkpoint(str(out_dir / "best.pt"), **payload)
        save_checkpoint(str(out_dir / "last.pt"), **payload)
        if epoch % int(cfg["training"].get("save_every", 5)) == 0:
            save_checkpoint(str(out_dir / f"epoch_{epoch:03d}.pt"), **payload)
        if patience > 0 and bad_epochs >= patience:
            print(f"Early stopping triggered at epoch {epoch}: val_loss did not improve for {bad_epochs} consecutive epochs.")
            break

    best_path = out_dir / "best.pt"
    if best_path.exists():
        ckpt = _load_checkpoint(str(best_path))
        model.load_state_dict(ckpt["model"])
    test_metrics = evaluate(
        model,
        test_loader,
        proxy_bundle,
        device,
        future_proxy_mode,
        threshold,
        loss_cfg,
        risk_thresholds,
        amp_enabled,
        split="test",
    )
    payload = {
        "config": args.config,
        "proxy_config": args.proxy_config,
        "proxy_checkpoint": args.proxy_checkpoint,
        "threshold": threshold,
        "risk_thresholds": risk_thresholds,
        "future_proxy_mode": future_proxy_mode,
        "test": test_metrics,
    }
    with open(out_dir / "cooling_risk_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    rows = [{"event_type": event_type, **vals} for event_type, vals in test_metrics["by_event"].items()]
    lead_rows = []
    for key, vals in test_metrics["by_lead_event"].items():
        lead, event_type = key.split("/", 1)
        lead_rows.append({"lead_day": int(lead.replace("day", "")), "event_type": event_type, **vals})
    write_csv(out_dir / "cooling_risk_by_event.csv", rows)
    write_csv(out_dir / "cooling_risk_by_lead_event.csv", lead_rows)

    print()
    print("========== COOLING RISK TEST ==========")
    print(f"output: {out_dir}")
    print(f"future_proxy_mode: {future_proxy_mode}")
    print(f"loss={test_metrics['loss']:.6f}")
    for event_type in ("all", "strong_warming", "strong_cooling"):
        vals = test_metrics["by_event"][event_type]
        recall_key = "cool_recall_at_0.5"
        fp_key = "cool_fp_on_warming_rate_at_0.5"
        print(
            f"{event_type}: cool_prob={vals['cool_prob_mean']:.3f} warm_prob={vals['warm_prob_mean']:.3f} "
            f"cool_target_rate={vals['cool_target_rate']:.3f} "
            f"cool_recall@0.5={vals.get(recall_key, float('nan')):.3f} "
            f"cool_fp_on_warming@0.5={vals.get(fp_key, float('nan')):.3f}"
        )
    print("=======================================")


if __name__ == "__main__":
    main()

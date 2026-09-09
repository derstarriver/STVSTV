from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names, compute_channel_stats  # noqa: E402
from src.stv.unet_model import TemporalUNetBackbone  # noqa: E402
from src.stv.utils import default_device, ensure_dir, load_config, save_checkpoint, set_seed  # noqa: E402


class FutureProxyPredictor(nn.Module):
    """Predict future wind-forcing proxy maps from historical SST/wind fields."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        target_len: int,
        base_dim: int = 24,
        head_hidden_dim: int = 48,
        dropout: float = 0.1,
        temporal_modes: Sequence[str] = ("mean_last", "convgru", "convgru"),
    ) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.target_len = int(target_len)
        self.backbone = TemporalUNetBackbone(
            in_ch=int(in_channels),
            base_dim=int(base_dim),
            dropout=float(dropout),
            temporal_modes=list(temporal_modes),
        )
        hidden = max(int(head_hidden_dim), self.backbone.out_dim)
        self.head = nn.Sequential(
            nn.Conv2d(self.backbone.out_dim, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(_valid_groups(hidden, 8), hidden),
            nn.GELU(),
            nn.Dropout2d(float(dropout)),
            nn.Conv2d(hidden, self.target_len * self.out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        out = self.head(feat)
        b, _, h, w = out.shape
        return out.view(b, self.target_len, self.out_channels, h, w)


def _valid_groups(channels: int, requested: int) -> int:
    requested = max(int(requested), 1)
    for groups in range(min(requested, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _load_checkpoint(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _stats_signature(cfg: dict, channel_names: List[str]) -> dict:
    data_cfg = cfg["data"]
    return {
        "channels": channel_names,
        "sst_path": data_cfg.get("sst_path"),
        "wind_path": data_cfg.get("wind_path"),
        "ocean_mask_path": data_cfg.get("ocean_mask_path"),
        "ocean_mask_var": data_cfg.get("ocean_mask_var", "ocean_mask"),
        "use_sst_anomaly": data_cfg.get("use_sst_anomaly", False),
        "climatology_path": data_cfg.get("climatology_path"),
        "climatology_var": data_cfg.get("climatology_var", "sst_climatology"),
        "train_start": data_cfg.get("train_start"),
        "train_end": data_cfg.get("train_end"),
        "input_len": data_cfg.get("input_len"),
        "train_stride": data_cfg.get("train_stride", data_cfg.get("window_stride", 1)),
    }


def _proxy_signature(cfg: dict, target_leads: Sequence[int], proxy_names: Sequence[str]) -> dict:
    data_cfg = cfg["data"]
    return {
        "sst_path": data_cfg.get("sst_path"),
        "wind_path": data_cfg.get("wind_path"),
        "ocean_mask_path": data_cfg.get("ocean_mask_path"),
        "ocean_mask_var": data_cfg.get("ocean_mask_var", "ocean_mask"),
        "proxy_names": list(proxy_names),
        "target_leads": list(target_leads),
        "train_start": data_cfg.get("train_start"),
        "train_end": data_cfg.get("train_end"),
        "input_len": data_cfg.get("input_len"),
        "pred_len": data_cfg.get("pred_len"),
        "train_stride": data_cfg.get("train_stride", data_cfg.get("window_stride", 1)),
    }


def _load_or_compute_channel_stats(cfg: dict, channel_names: List[str], out_dir: Path) -> ChannelStats:
    signature = _stats_signature(cfg, channel_names)
    stats_path = out_dir / "channel_stats.json"
    if bool(cfg["data"].get("stats_cache", True)) and stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("signature") == signature:
            print(f"Loaded cached channel stats from {stats_path}")
            return ChannelStats(
                mean=np.asarray(payload["mean"], dtype=np.float32),
                std=np.asarray(payload["std"], dtype=np.float32),
            )
        print(f"Ignoring stale channel stats cache: {stats_path}")

    print("Computing channel stats...")
    train_base = NetCDFSequenceDataset(cfg["data"], "train", channel_names)
    stats = compute_channel_stats(train_base, cfg["data"].get("stats_max_samples"))
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "signature": signature,
                "channels": channel_names,
                "mean": stats.mean.tolist(),
                "std": stats.std.tolist(),
            },
            f,
            indent=2,
        )
    return stats


def _load_or_compute_proxy_stats(
    cfg: dict,
    train_ds: NetCDFSequenceDataset,
    out_dir: Path,
    target_indices: Sequence[int],
    proxy_names: Sequence[str],
) -> ChannelStats:
    stats_path = out_dir / "future_proxy_stats.json"
    signature = _proxy_signature(cfg, [idx + 1 for idx in target_indices], proxy_names)
    if bool(cfg["data"].get("stats_cache", True)) and stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("signature") == signature:
            print(f"Loaded cached future proxy stats from {stats_path}")
            return ChannelStats(
                mean=np.asarray(payload["mean"], dtype=np.float32),
                std=np.asarray(payload["std"], dtype=np.float32),
            )
        print(f"Ignoring stale future proxy stats cache: {stats_path}")

    print("Computing future proxy stats...")
    c = len(proxy_names)
    sums = np.zeros(c, dtype=np.float64)
    sq_sums = np.zeros(c, dtype=np.float64)
    counts = np.zeros(c, dtype=np.float64)
    for j in tqdm(range(len(train_ds)), desc="future proxy stats"):
        sample = train_ds[j]
        target = sample["future_forcing"].numpy()[np.asarray(target_indices)]
        mask = sample["mask"].numpy()[np.asarray(target_indices)] > 0
        for ch in range(c):
            valid = mask[:, 0] & np.isfinite(target[:, ch])
            if not np.any(valid):
                continue
            vals = target[:, ch][valid].astype(np.float64)
            sums[ch] += vals.sum()
            sq_sums[ch] += np.square(vals).sum()
            counts[ch] += vals.size
    mean = sums / np.maximum(counts, 1.0)
    var = sq_sums / np.maximum(counts, 1.0) - np.square(mean)
    std = np.sqrt(np.maximum(var, 1e-6))
    stats = ChannelStats(mean=mean.astype(np.float32), std=std.astype(np.float32))
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "signature": signature,
                "proxy_names": list(proxy_names),
                "target_leads": [idx + 1 for idx in target_indices],
                "mean": stats.mean.tolist(),
                "std": stats.std.tolist(),
                "count": counts.tolist(),
            },
            f,
            indent=2,
        )
    return stats


def _select_proxy_target(
    batch: Dict[str, torch.Tensor],
    target_indices: Sequence[int],
    proxy_mean: torch.Tensor,
    proxy_std: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = torch.as_tensor(target_indices, dtype=torch.long, device=device)
    target_raw = batch["future_forcing"].to(device, non_blocking=True).index_select(1, idx)
    mask = batch["mask"].to(device, non_blocking=True).index_select(1, idx)
    mean = proxy_mean[None, None, :, None, None].to(device=device, dtype=target_raw.dtype)
    std = proxy_std[None, None, :, None, None].to(device=device, dtype=target_raw.dtype)
    target = (target_raw - mean) / std
    return target, target_raw, mask


def _masked_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    mae_weight: float,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    valid = mask.to(dtype=pred.dtype).expand_as(pred)
    if weight is not None:
        sample_weight = weight.to(device=pred.device, dtype=pred.dtype).expand_as(pred)
        sample_weight = torch.nan_to_num(sample_weight, nan=0.0, posinf=0.0, neginf=0.0)
        valid = valid * sample_weight
    finite = torch.isfinite(pred) & torch.isfinite(target) & torch.isfinite(valid)
    valid = torch.where(finite, valid, torch.zeros_like(valid))
    denom = valid.sum().clamp_min(1.0)
    pred_safe = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    target_safe = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    diff = pred_safe - target_safe
    mse = (diff.square() * valid).sum() / denom
    mae = (diff.abs() * valid).sum() / denom
    return mse + float(mae_weight) * mae


def _target_tendency(
    batch: Dict[str, torch.Tensor],
    target_indices: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    idx = torch.as_tensor(target_indices, dtype=torch.long, device=device)
    y = batch["y"].to(device, non_blocking=True).index_select(1, idx)
    last = batch["last_sst"].to(device, non_blocking=True)
    if last.ndim == 3:
        last = last[:, None]
    return y - last[:, None]


def _lead_weight_tensor(
    cfg: Dict,
    target_indices: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    lead_weights = cfg.get("lead_weights", {})
    values = []
    for idx in target_indices:
        lead = int(idx) + 1
        values.append(float(lead_weights.get(str(lead), lead_weights.get(lead, 1.0))))
    return torch.as_tensor(values, device=device, dtype=dtype).view(1, len(values), 1, 1, 1)


def _targeted_proxy_weight(
    batch: Dict[str, torch.Tensor],
    target_raw: torch.Tensor,
    mask: torch.Tensor,
    target_indices: Sequence[int],
    proxy_names: Sequence[str],
    cfg: Dict,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    tendency = _target_tendency(batch, target_indices, device)
    valid = mask.to(device=device, dtype=dtype)
    weight = torch.ones_like(valid) * _lead_weight_tensor(cfg, target_indices, device, dtype)

    threshold = float(cfg.get("tendency_threshold", cfg.get("threshold", 0.5)))
    strong_abs_weight = float(cfg.get("strong_abs_weight", 0.0))
    strong_cooling_weight = float(cfg.get("strong_cooling_weight", 0.0))
    strong_warming_weight = float(cfg.get("strong_warming_weight", 0.0))
    if strong_abs_weight:
        weight = weight + strong_abs_weight * (tendency.abs() >= threshold).to(dtype=dtype)
    if strong_cooling_weight:
        weight = weight + strong_cooling_weight * (tendency <= -threshold).to(dtype=dtype)
    if strong_warming_weight:
        weight = weight + strong_warming_weight * (tendency >= threshold).to(dtype=dtype)

    high_stress_weight = float(cfg.get("high_stress_weight", 0.0))
    if high_stress_weight:
        high_stress_channel = str(cfg.get("high_stress_channel", "cumulative_stress"))
        if high_stress_channel in proxy_names:
            ch = proxy_names.index(high_stress_channel)
            high_stress_threshold = float(cfg.get("high_stress_threshold", 64.0))
            high_stress = target_raw[:, :, ch : ch + 1] >= high_stress_threshold
            weight = weight + high_stress_weight * high_stress.to(dtype=dtype)

    max_weight = float(cfg.get("max_weight", 0.0))
    if max_weight > 0:
        weight = weight.clamp(max=max_weight)
    return weight * valid


def _vector_direction_loss(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    target_raw: torch.Tensor,
    mask: torch.Tensor,
    proxy_mean: torch.Tensor,
    proxy_std: torch.Tensor,
    proxy_names: Sequence[str],
    cfg: Dict,
) -> torch.Tensor:
    direction_weight = float(cfg.get("direction_consistency_weight", 0.0))
    if direction_weight <= 0:
        return pred_norm.new_zeros(())
    pair = cfg.get("direction_pair", ["cumulative_stress_u", "cumulative_stress_v"])
    if len(pair) != 2 or pair[0] not in proxy_names or pair[1] not in proxy_names:
        return pred_norm.new_zeros(())
    u_idx = proxy_names.index(pair[0])
    v_idx = proxy_names.index(pair[1])
    calc_dtype = torch.float32
    pred_norm_f = pred_norm.to(dtype=calc_dtype)
    target_raw_f = target_raw.to(device=pred_norm.device, dtype=calc_dtype)
    mean = proxy_mean.to(device=pred_norm.device, dtype=calc_dtype).view(1, 1, -1, 1, 1)
    std = proxy_std.to(device=pred_norm.device, dtype=calc_dtype).view(1, 1, -1, 1, 1).clamp_min(1e-6)
    pred_raw = pred_norm_f * std + mean
    pred_vec = torch.stack([pred_raw[:, :, u_idx], pred_raw[:, :, v_idx]], dim=2)
    target_vec = torch.stack([target_raw_f[:, :, u_idx], target_raw_f[:, :, v_idx]], dim=2)
    finite_vec = torch.isfinite(pred_vec).all(dim=2) & torch.isfinite(target_vec).all(dim=2)
    pred_vec = torch.nan_to_num(pred_vec, nan=0.0, posinf=0.0, neginf=0.0)
    target_vec = torch.nan_to_num(target_vec, nan=0.0, posinf=0.0, neginf=0.0)
    pred_norm_vec = torch.linalg.vector_norm(pred_vec, dim=2, keepdim=False)
    target_norm_vec = torch.linalg.vector_norm(target_vec, dim=2, keepdim=False)
    valid = mask[:, :, 0].to(device=pred_norm.device, dtype=calc_dtype)
    min_target_magnitude = float(cfg.get("direction_min_target_magnitude", 5.0))
    valid = valid * finite_vec.to(dtype=calc_dtype)
    valid = valid * (target_norm_vec >= min_target_magnitude).to(dtype=calc_dtype)
    if bool(cfg.get("direction_high_stress_only", False)):
        high_stress_channel = str(cfg.get("high_stress_channel", "cumulative_stress"))
        if high_stress_channel in proxy_names:
            ch = proxy_names.index(high_stress_channel)
            high_stress_threshold = float(cfg.get("high_stress_threshold", 64.0))
            valid = valid * (target_raw_f[:, :, ch] >= high_stress_threshold).to(dtype=calc_dtype)
    denom = valid.sum().clamp_min(1.0)
    cos = (pred_vec * target_vec).sum(dim=2) / (pred_norm_vec * target_norm_vec + 1e-6)
    loss = (1.0 - cos.clamp(-1.0, 1.0)) * valid
    return (direction_weight * loss.sum() / denom).to(dtype=pred_norm.dtype)


def _proxy_training_loss(
    pred: torch.Tensor,
    target_norm: torch.Tensor,
    target_raw: torch.Tensor,
    mask: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    target_indices: Sequence[int],
    proxy_mean: torch.Tensor,
    proxy_std: torch.Tensor,
    proxy_names: Sequence[str],
    mae_weight: float,
    targeted_cfg: Optional[Dict],
    device: torch.device,
) -> torch.Tensor:
    if not targeted_cfg or not bool(targeted_cfg.get("enabled", False)):
        return _masked_loss(pred, target_norm, mask, mae_weight)
    weight = _targeted_proxy_weight(
        batch,
        target_raw,
        mask,
        target_indices,
        proxy_names,
        targeted_cfg,
        device,
        pred.dtype,
    )
    loss = _masked_loss(pred, target_norm, mask, mae_weight, weight=weight)
    loss = loss + _vector_direction_loss(
        pred,
        target_norm,
        target_raw,
        mask,
        proxy_mean,
        proxy_std,
        proxy_names,
        targeted_cfg,
    )
    return loss


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    target_indices: Sequence[int],
    proxy_mean: torch.Tensor,
    proxy_std: torch.Tensor,
    proxy_names: Sequence[str],
    mae_weight: float,
    targeted_cfg: Optional[Dict],
    grad_clip: float,
    amp: bool,
    accumulation_steps: int,
    desc: str,
) -> Dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_batches = len(loader)
    accumulation_steps = max(int(accumulation_steps), 1)
    n = 0
    for step_idx, batch in enumerate(tqdm(loader, desc=desc, leave=False), start=1):
        x = batch["x"].to(device, non_blocking=True)
        target, target_raw, mask = _select_proxy_target(batch, target_indices, proxy_mean, proxy_std, device)
        with torch.amp.autocast("cuda", enabled=amp):
            pred = model(x)
            loss = _proxy_training_loss(
                pred,
                target,
                target_raw,
                mask,
                batch,
                target_indices,
                proxy_mean,
                proxy_std,
                proxy_names,
                mae_weight,
                targeted_cfg,
                device,
            )
        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite proxy training loss detected. "
                "This usually indicates invalid targets, weights, or a corrupted checkpoint."
            )
        group_start = ((step_idx - 1) // accumulation_steps) * accumulation_steps + 1
        group_end = min(group_start + accumulation_steps - 1, total_batches)
        group_size = group_end - group_start + 1
        scaler.scale(loss / group_size).backward()
        if step_idx == group_end:
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach().cpu())
        n += 1
    return {"loss": total_loss / max(n, 1)}


class _MomentAccumulator:
    def __init__(self) -> None:
        self.count = 0.0
        self.se = 0.0
        self.ae = 0.0
        self.sum_pred = 0.0
        self.sum_target = 0.0
        self.sum_pred2 = 0.0
        self.sum_target2 = 0.0
        self.sum_cross = 0.0

    def update(self, pred: np.ndarray, target: np.ndarray, valid: np.ndarray) -> None:
        if not np.any(valid):
            return
        p = pred[valid].astype(np.float64)
        t = target[valid].astype(np.float64)
        diff = p - t
        self.count += float(p.size)
        self.se += float(np.square(diff).sum())
        self.ae += float(np.abs(diff).sum())
        self.sum_pred += float(p.sum())
        self.sum_target += float(t.sum())
        self.sum_pred2 += float(np.square(p).sum())
        self.sum_target2 += float(np.square(t).sum())
        self.sum_cross += float((p * t).sum())

    def as_dict(self) -> Dict[str, float]:
        if self.count <= 0:
            return {"count": 0.0, "mse": math.nan, "rmse": math.nan, "mae": math.nan, "corr": math.nan}
        mse = self.se / self.count
        mae = self.ae / self.count
        pred_mean = self.sum_pred / self.count
        target_mean = self.sum_target / self.count
        cov = self.sum_cross / self.count - pred_mean * target_mean
        pred_var = max(self.sum_pred2 / self.count - pred_mean * pred_mean, 0.0)
        target_var = max(self.sum_target2 / self.count - target_mean * target_mean, 0.0)
        denom = math.sqrt(pred_var * target_var)
        corr = cov / denom if denom > 1e-12 else math.nan
        return {"count": self.count, "mse": mse, "rmse": math.sqrt(mse), "mae": mae, "corr": corr}


class _AngleAccumulator:
    def __init__(self) -> None:
        self.count = 0.0
        self.sum_deg = 0.0

    def update(
        self,
        pred_u: np.ndarray,
        pred_v: np.ndarray,
        target_u: np.ndarray,
        target_v: np.ndarray,
        valid: np.ndarray,
    ) -> None:
        if not np.any(valid):
            return
        pu = pred_u[valid].astype(np.float64)
        pv = pred_v[valid].astype(np.float64)
        tu = target_u[valid].astype(np.float64)
        tv = target_v[valid].astype(np.float64)
        denom = np.sqrt(pu * pu + pv * pv) * np.sqrt(tu * tu + tv * tv)
        good = denom > 1e-8
        if not np.any(good):
            return
        cosang = np.clip((pu[good] * tu[good] + pv[good] * tv[good]) / denom[good], -1.0, 1.0)
        deg = np.degrees(np.arccos(cosang))
        self.count += float(deg.size)
        self.sum_deg += float(deg.sum())

    def as_dict(self) -> Dict[str, float]:
        return {
            "count": self.count,
            "mean_angle_error_deg": self.sum_deg / self.count if self.count > 0 else math.nan,
        }


def _event_masks(batch: Dict[str, torch.Tensor], target_indices: Sequence[int], threshold: float, device: torch.device) -> Dict[str, torch.Tensor]:
    idx = torch.as_tensor(target_indices, dtype=torch.long, device=device)
    y = batch["y"].to(device, non_blocking=True).index_select(1, idx)
    mask = batch["mask"].to(device, non_blocking=True).index_select(1, idx) > 0
    last = batch["last_sst"].to(device, non_blocking=True)
    if last.ndim == 3:
        last = last[:, None]
    tendency = y - last[:, None]
    return {
        "all": mask,
        "strong_abs": mask & (tendency.abs() >= float(threshold)),
        "strong_warming": mask & (tendency >= float(threshold)),
        "strong_cooling": mask & (tendency <= -float(threshold)),
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_indices: Sequence[int],
    proxy_mean: torch.Tensor,
    proxy_std: torch.Tensor,
    proxy_names: Sequence[str],
    mae_weight: float,
    targeted_cfg: Optional[Dict],
    amp: bool,
    threshold: float,
    split: str,
) -> Dict:
    model.eval()
    norm_total = _MomentAccumulator()
    groups = ("all", "strong_abs", "strong_warming", "strong_cooling")
    by_group_proxy = {(group, name): _MomentAccumulator() for group in groups for name in proxy_names}
    by_lead_proxy = {
        (group, lead_idx + 1, name): _MomentAccumulator()
        for group in groups
        for lead_idx in target_indices
        for name in proxy_names
    }
    angle_pairs = []
    name_to_idx = {name: idx for idx, name in enumerate(proxy_names)}
    if "direction_u" in name_to_idx and "direction_v" in name_to_idx:
        angle_pairs.append(("direction", name_to_idx["direction_u"], name_to_idx["direction_v"]))
    if "cumulative_stress_u" in name_to_idx and "cumulative_stress_v" in name_to_idx:
        angle_pairs.append(("cumulative_stress", name_to_idx["cumulative_stress_u"], name_to_idx["cumulative_stress_v"]))
    by_angle = {(group, pair_name): _AngleAccumulator() for group in groups for pair_name, _, _ in angle_pairs}

    proxy_mean_np = proxy_mean.cpu().numpy().astype(np.float32)
    proxy_std_np = proxy_std.cpu().numpy().astype(np.float32)
    total_loss = 0.0
    n = 0
    for batch in tqdm(loader, desc=f"proxy eval {split}", leave=False):
        x = batch["x"].to(device, non_blocking=True)
        target_norm, target_raw, mask = _select_proxy_target(batch, target_indices, proxy_mean, proxy_std, device)
        with torch.amp.autocast("cuda", enabled=amp):
            pred_norm = model(x)
            loss = _proxy_training_loss(
                pred_norm,
                target_norm,
                target_raw,
                mask,
                batch,
                target_indices,
                proxy_mean,
                proxy_std,
                proxy_names,
                mae_weight,
                targeted_cfg,
                device,
            )
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite proxy evaluation loss detected on split={split}. "
                "Check proxy targets, masks, or checkpoint values."
            )
        total_loss += float(loss.detach().cpu())
        n += 1

        valid_base = mask.detach().cpu().numpy() > 0
        event_masks = {
            name: tensor.detach().cpu().numpy() > 0
            for name, tensor in _event_masks(batch, target_indices, threshold, device).items()
        }
        pred_norm_np = pred_norm.detach().float().cpu().numpy()
        target_norm_np = target_norm.detach().float().cpu().numpy()
        pred_raw_np = pred_norm_np * proxy_std_np[None, None, :, None, None] + proxy_mean_np[None, None, :, None, None]
        target_raw_np = target_raw.detach().float().cpu().numpy()

        norm_total.update(pred_norm_np, target_norm_np, np.broadcast_to(valid_base, pred_norm_np.shape))
        for group in groups:
            valid_group = event_masks[group]
            for ch, proxy_name in enumerate(proxy_names):
                by_group_proxy[(group, proxy_name)].update(
                    pred_raw_np[:, :, ch],
                    target_raw_np[:, :, ch],
                    valid_group[:, :, 0],
                )
                for local_lead_idx, lead_idx in enumerate(target_indices):
                    by_lead_proxy[(group, lead_idx + 1, proxy_name)].update(
                        pred_raw_np[:, local_lead_idx, ch],
                        target_raw_np[:, local_lead_idx, ch],
                        valid_group[:, local_lead_idx, 0],
                    )
            for pair_name, u_idx, v_idx in angle_pairs:
                by_angle[(group, pair_name)].update(
                    pred_raw_np[:, :, u_idx],
                    pred_raw_np[:, :, v_idx],
                    target_raw_np[:, :, u_idx],
                    target_raw_np[:, :, v_idx],
                    valid_group[:, :, 0],
                )

    return {
        "split": split,
        "loss": total_loss / max(n, 1),
        "normalized": norm_total.as_dict(),
        "by_group_proxy": {
            f"{group}/{proxy_name}": acc.as_dict()
            for (group, proxy_name), acc in by_group_proxy.items()
        },
        "by_lead_proxy": {
            f"{group}/day{lead}/{proxy_name}": acc.as_dict()
            for (group, lead, proxy_name), acc in by_lead_proxy.items()
        },
        "angle": {
            f"{group}/{pair_name}": acc.as_dict()
            for (group, pair_name), acc in by_angle.items()
        },
    }


def _write_group_proxy_csv(path: Path, metrics: Dict, proxy_names: Sequence[str]) -> None:
    rows = []
    for key, vals in metrics["by_group_proxy"].items():
        group, proxy = key.split("/", 1)
        rows.append({"group": group, "proxy": proxy, **vals})
    rows.sort(key=lambda row: (row["group"], proxy_names.index(row["proxy"]) if row["proxy"] in proxy_names else 999))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "proxy", "count", "mse", "rmse", "mae", "corr"])
        writer.writeheader()
        writer.writerows(rows)


def _write_lead_proxy_csv(path: Path, metrics: Dict, proxy_names: Sequence[str]) -> None:
    rows = []
    for key, vals in metrics["by_lead_proxy"].items():
        group, lead, proxy = key.split("/", 2)
        rows.append({"group": group, "lead_day": int(lead.replace("day", "")), "proxy": proxy, **vals})
    rows.sort(key=lambda row: (row["group"], row["lead_day"], proxy_names.index(row["proxy"]) if row["proxy"] in proxy_names else 999))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "lead_day", "proxy", "count", "mse", "rmse", "mae", "corr"])
        writer.writeheader()
        writer.writerows(rows)


def _write_angle_csv(path: Path, metrics: Dict) -> None:
    rows = []
    for key, vals in metrics["angle"].items():
        group, vector_name = key.split("/", 1)
        rows.append({"group": group, "vector": vector_name, **vals})
    rows.sort(key=lambda row: (row["group"], row["vector"]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "vector", "count", "mean_angle_error_deg"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--init-from", default=None, help="Load model weights only, then train from epoch 1 with this config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    out_dir = ensure_dir(cfg["output_dir"])
    device = default_device()

    channel_names = build_channel_names(cfg)
    proxy_names = list(cfg["data"].get("return_future_wind_proxy_channels", []))
    if not proxy_names:
        raise ValueError("data.return_future_wind_proxy_channels must define proxy targets.")
    proxy_cfg = cfg.get("model", {}).get("future_proxy_predictor", {})
    target_leads = [int(v) for v in proxy_cfg.get("target_leads", [1, 2, 3, 4, 5])]
    pred_len = int(cfg["data"]["pred_len"])
    bad = [lead for lead in target_leads if lead < 1 or lead > pred_len]
    if bad:
        raise ValueError(f"target_leads must be within 1..{pred_len}, got {bad}.")
    target_indices = [lead - 1 for lead in target_leads]

    input_stats = _load_or_compute_channel_stats(cfg, channel_names, out_dir)
    train_ds = NetCDFSequenceDataset(cfg["data"], "train", channel_names, stats=input_stats)
    val_ds = NetCDFSequenceDataset(cfg["data"], "val", channel_names, stats=input_stats)
    test_ds = NetCDFSequenceDataset(cfg["data"], "test", channel_names, stats=input_stats)
    proxy_stats = _load_or_compute_proxy_stats(cfg, train_ds, out_dir, target_indices, proxy_names)
    proxy_mean = torch.as_tensor(proxy_stats.mean, dtype=torch.float32)
    proxy_std = torch.as_tensor(np.maximum(proxy_stats.std, 1e-6), dtype=torch.float32)

    print(f"Train samples: {len(train_ds)}")
    print(f"Val samples: {len(val_ds)}")
    print(f"Test samples: {len(test_ds)}")
    print(f"Proxy targets: leads={target_leads} channels={proxy_names}")

    num_workers = int(cfg["data"].get("num_workers", 0))
    batch_size = int(cfg["training"].get("batch_size", 4))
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

    model = FutureProxyPredictor(
        in_channels=len(channel_names),
        out_channels=len(proxy_names),
        target_len=len(target_leads),
        base_dim=int(proxy_cfg.get("base_dim", 24)),
        head_hidden_dim=int(proxy_cfg.get("head_hidden_dim", 48)),
        dropout=float(proxy_cfg.get("dropout", 0.1)),
        temporal_modes=list(proxy_cfg.get("temporal_modes", ["mean_last", "convgru", "convgru"])),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"].get("lr", 2e-4)),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
    )
    amp_enabled = bool(cfg["training"].get("amp", True)) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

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
        print(f"Initialized model weights from {args.init_from}")

    mae_weight = float(cfg["training"].get("loss_mae_weight", 0.2))
    targeted_cfg = cfg["training"].get("targeted_proxy_loss", {})
    if not bool(targeted_cfg.get("enabled", False)):
        targeted_cfg = None
    else:
        print(f"Targeted proxy loss enabled: {targeted_cfg}")
    grad_clip = float(cfg["training"].get("grad_clip", 0.0))
    accumulation_steps = int(cfg["training"].get("accumulation_steps", 1))
    total_epochs = int(cfg["training"].get("epochs", 30))
    patience = int(cfg["training"].get("early_stopping_patience", 0))
    threshold = float(cfg["training"].get("tendency_loss_threshold", 0.5))

    for epoch in range(start_epoch, total_epochs + 1):
        print(f"Starting epoch {epoch}/{total_epochs}")
        tr = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            target_indices,
            proxy_mean,
            proxy_std,
            proxy_names,
            mae_weight,
            targeted_cfg,
            grad_clip,
            amp_enabled,
            accumulation_steps,
            desc=f"proxy train epoch {epoch}/{total_epochs}",
        )
        va = evaluate_model(
            model,
            val_loader,
            device,
            target_indices,
            proxy_mean,
            proxy_std,
            proxy_names,
            mae_weight,
            targeted_cfg,
            amp_enabled,
            threshold,
            split="val",
        )
        val_loss = float(va["loss"])
        norm = va["normalized"]
        print(
            f"epoch={epoch:03d}/{total_epochs:03d} "
            f"train_loss={tr['loss']:.6f} val_loss={val_loss:.6f} "
            f"val_norm_rmse={norm['rmse']:.6f} val_norm_mae={norm['mae']:.6f}"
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
            "channel_names": channel_names,
            "proxy_names": proxy_names,
            "target_leads": target_leads,
            "input_stats_mean": input_stats.mean.tolist(),
            "input_stats_std": input_stats.std.tolist(),
            "proxy_stats_mean": proxy_stats.mean.tolist(),
            "proxy_stats_std": proxy_stats.std.tolist(),
            "val": va,
            "best": best,
            "bad_epochs": bad_epochs,
        }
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
    test_metrics = evaluate_model(
        model,
        test_loader,
        device,
        target_indices,
        proxy_mean,
        proxy_std,
        proxy_names,
        mae_weight,
        targeted_cfg,
        amp_enabled,
        threshold,
        split="test",
    )
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    _write_group_proxy_csv(out_dir / "test_by_group_proxy.csv", test_metrics, proxy_names)
    _write_lead_proxy_csv(out_dir / "test_by_lead_proxy.csv", test_metrics, proxy_names)
    _write_angle_csv(out_dir / "test_angle_metrics.csv", test_metrics)

    print()
    print("========== FUTURE PROXY PREDICTOR TEST ==========")
    print(f"output: {out_dir}")
    print(f"loss={test_metrics['loss']:.6f} norm_rmse={test_metrics['normalized']['rmse']:.6f} norm_mae={test_metrics['normalized']['mae']:.6f}")
    for group in ("all", "strong_abs", "strong_warming", "strong_cooling"):
        values = [
            f"{name}:rmse={test_metrics['by_group_proxy'][f'{group}/{name}']['rmse']:.3f},corr={test_metrics['by_group_proxy'][f'{group}/{name}']['corr']:.3f}"
            for name in proxy_names
        ]
        print(f"{group}: " + " | ".join(values))
    for key, vals in sorted(test_metrics["angle"].items()):
        print(f"{key}: angle_error_deg={vals['mean_angle_error_deg']:.2f}")
    print("=================================================")


if __name__ == "__main__":
    main()

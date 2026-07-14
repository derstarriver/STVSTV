import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
# python scripts/diagnose_odam.py \
#   --config configs/stvformer_dynamics.yaml \
#   --odam-checkpoint outputs/stvformer_dynamics/best.pt \
#   --base-checkpoint outputs/stvformer_no_odam_mask_0utc/best.pt \
#   --output outputs/odam_vs_no_odam_diagnosis
#
# 对比不使用OADM模块的，分析ODAM的问题出现在哪里，
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names
from src.stv.model import STVDynamicsModel
from src.stv.utils import default_device, ensure_dir, load_config


DYN_NAMES = [
    "u10",
    "v10",
    "sla",
    "wind_speed",
    "wind_curl",
    "wind_div",
    "sla_grad",
    "u_geo",
    "v_geo",
    "adv_proxy",
]


def load_checkpoint(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(num, np.nan, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def write_csv(path: Path, rows: Iterable[Dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_map(path: Path, data: np.ndarray, title: str, cmap: str = "coolwarm", center_zero: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    masked = np.ma.masked_invalid(data)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    kwargs = {}
    if center_zero:
        vmax = float(np.nanmax(np.abs(data))) if np.isfinite(data).any() else 1.0
        vmax = max(vmax, 1e-6)
        kwargs = {"vmin": -vmax, "vmax": vmax}
    im = ax.imshow(masked, origin="lower", cmap=cmap, **kwargs)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_curve(path: Path, x: Iterable[int], series: Dict[str, Iterable[float]], title: str, ylabel: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for name, values in series.items():
        ax.plot(list(x), list(values), marker="o", linewidth=1.8, label=name)
    ax.set_title(title)
    ax.set_xlabel("Lead day")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def grad_x(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    out[..., 1:-1] = (x[..., 2:] - x[..., :-2]) * 0.5
    out[..., 0] = x[..., 1] - x[..., 0]
    out[..., -1] = x[..., -1] - x[..., -2]
    return out


def grad_y(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    out[..., 1:-1, :] = (x[..., 2:, :] - x[..., :-2, :]) * 0.5
    out[..., 0, :] = x[..., 1, :] - x[..., 0, :]
    out[..., -1, :] = x[..., -1, :] - x[..., -2, :]
    return out


def grad_mag(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(grad_x(x).square() + grad_y(x).square() + 1e-8)


def dilate_bool(mask: torch.Tensor, steps: int) -> torch.Tensor:
    x = mask.to(dtype=torch.float32)
    for _ in range(steps):
        x = torch.nn.functional.max_pool2d(x[:, None], kernel_size=3, stride=1, padding=1)[:, 0]
    return x > 0


def build_region_masks(y: torch.Tensor, mask: torch.Tensor, pers: torch.Tensor) -> Dict[str, torch.Tensor]:
    valid = mask > 0
    tendency = y - pers
    abs_tendency = tendency.abs()
    sst_grad = grad_mag(y)
    grad_values = sst_grad[valid]
    if grad_values.numel() > 0:
        grad_thr = torch.quantile(grad_values.float(), 0.8)
    else:
        grad_thr = torch.tensor(float("inf"), device=y.device)

    ocean2d = valid.any(dim=(0, 1, 2))
    non_ocean = ~ocean2d
    coast2d = dilate_bool(non_ocean[None], steps=2)[0] & ocean2d
    coast = coast2d[None, None, None, :, :].expand_as(valid) & valid
    open_ocean = (~coast2d)[None, None, None, :, :].expand_as(valid) & valid

    return {
        "all": valid,
        "weak_abs_lt_0.2C": valid & (abs_tendency < 0.2),
        "medium_abs_0.2_0.5C": valid & (abs_tendency >= 0.2) & (abs_tendency < 0.5),
        "strong_abs_ge_0.5C": valid & (abs_tendency >= 0.5),
        "front_top20_sst_grad": valid & (sst_grad >= grad_thr),
        "coastal_proxy": coast,
        "open_ocean_proxy": open_ocean,
    }


def update_region(region_stats: Dict[str, Dict[str, float]], name: str, err: torch.Tensor, region: torch.Tensor) -> None:
    count = float(region.sum().detach().cpu())
    if count <= 0:
        return
    region_f = region.to(dtype=err.dtype)
    region_stats[name]["sse"] += float((err.square() * region_f).sum().detach().cpu())
    region_stats[name]["sae"] += float((err.abs() * region_f).sum().detach().cpu())
    region_stats[name]["count"] += count


def finalize_region_rows(
    odam_stats: Dict[str, Dict[str, float]],
    base_stats: Dict[str, Dict[str, float]],
) -> List[Dict]:
    rows = []
    for name in odam_stats:
        oc = odam_stats[name]["count"]
        bc = base_stats[name]["count"]
        odam_mse = odam_stats[name]["sse"] / oc if oc > 0 else np.nan
        base_mse = base_stats[name]["sse"] / bc if bc > 0 else np.nan
        odam_mae = odam_stats[name]["sae"] / oc if oc > 0 else np.nan
        base_mae = base_stats[name]["sae"] / bc if bc > 0 else np.nan
        odam_rmse = float(np.sqrt(odam_mse)) if np.isfinite(odam_mse) else np.nan
        base_rmse = float(np.sqrt(base_mse)) if np.isfinite(base_mse) else np.nan
        rows.append(
            {
                "region": name,
                "count": oc,
                "odam_rmse_C": odam_rmse,
                "base_rmse_C": base_rmse,
                "rmse_delta_odam_minus_base": odam_rmse - base_rmse,
                "rmse_improvement_vs_base": (base_rmse - odam_rmse) / max(base_rmse, 1e-8)
                if np.isfinite(base_rmse)
                else np.nan,
                "odam_mae_C": odam_mae,
                "base_mae_C": base_mae,
                "mae_delta_odam_minus_base": odam_mae - base_mae,
            }
        )
    return rows


def model_from_checkpoint(ckpt: dict, data_cfg: Dict, fallback_cfg: Dict, channel_names: List[str]) -> STVDynamicsModel:
    model_cfg = ckpt.get("config", fallback_cfg)
    model_cfg = dict(model_cfg)
    model_cfg["data"] = dict(data_cfg)
    return STVDynamicsModel(model_cfg, channel_names)


def stats_from_checkpoint(ckpt: dict) -> ChannelStats:
    return ChannelStats(
        mean=np.asarray(ckpt["stats_mean"], dtype=np.float32),
        std=np.asarray(ckpt["stats_std"], dtype=np.float32),
    )


def denormalize_x(x: torch.Tensor, stats: ChannelStats) -> torch.Tensor:
    mean = torch.as_tensor(stats.mean, dtype=x.dtype, device=x.device)[None, None, :, None, None]
    std = torch.as_tensor(stats.std, dtype=x.dtype, device=x.device)[None, None, :, None, None]
    return x * std + mean


def dynamics_proxy_from_raw_x(x_raw: torch.Tensor, channel_names: List[str]) -> torch.Tensor:
    idx = {name: i for i, name in enumerate(channel_names)}
    sst = x_raw[:, :, idx["sst"]]
    u10 = x_raw[:, :, idx["u10"]]
    v10 = x_raw[:, :, idx["v10"]]
    sla = x_raw[:, :, idx["sla"]]

    wind_speed = torch.sqrt(u10.square() + v10.square() + 1e-6)
    du_dx, du_dy = grad_x(u10), grad_y(u10)
    dv_dx, dv_dy = grad_x(v10), grad_y(v10)
    wind_curl = dv_dx - du_dy
    wind_div = du_dx + dv_dy
    dsla_dx, dsla_dy = grad_x(sla), grad_y(sla)
    sla_grad = torch.sqrt(dsla_dx.square() + dsla_dy.square() + 1e-6)
    u_geo = -dsla_dy
    v_geo = dsla_dx
    adv_proxy = -(u_geo * grad_x(sst) + v_geo * grad_y(sst))
    return torch.stack([u10, v10, sla, wind_speed, wind_curl, wind_div, sla_grad, u_geo, v_geo, adv_proxy], dim=2)


def update_corr(acc: Dict[str, np.ndarray], dyn_last: torch.Tensor, tendency: torch.Tensor, mask: torch.Tensor) -> None:
    for lead_idx in range(tendency.shape[1]):
        target = tendency[:, lead_idx, 0]
        valid = mask[:, lead_idx, 0] > 0
        for dyn_idx, name in enumerate(DYN_NAMES):
            source = dyn_last[:, dyn_idx]
            region = valid & torch.isfinite(source) & torch.isfinite(target)
            count = int(region.sum().detach().cpu())
            if count <= 0:
                continue
            xs = source[region].double()
            ys = target[region].double()
            acc[name][lead_idx, 0] += float(xs.sum().detach().cpu())
            acc[name][lead_idx, 1] += float(ys.sum().detach().cpu())
            acc[name][lead_idx, 2] += float((xs * xs).sum().detach().cpu())
            acc[name][lead_idx, 3] += float((ys * ys).sum().detach().cpu())
            acc[name][lead_idx, 4] += float((xs * ys).sum().detach().cpu())
            acc[name][lead_idx, 5] += count


def finalize_corr(acc: Dict[str, np.ndarray]) -> List[Dict]:
    rows = []
    for name, arr in acc.items():
        for lead_idx in range(arr.shape[0]):
            sx, sy, sxx, syy, sxy, n = arr[lead_idx]
            if n <= 2:
                corr = np.nan
            else:
                cov = sxy - sx * sy / n
                vx = sxx - sx * sx / n
                vy = syy - sy * sy / n
                corr = cov / np.sqrt(max(vx, 1e-12) * max(vy, 1e-12))
            rows.append({"proxy": name, "lead_day": lead_idx + 1, "pearson_corr_with_tendency": corr, "count": n})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare ODAM and no-ODAM checkpoints and diagnose where ODAM helps.")
    parser.add_argument("--config", required=True, help="Data config used to build the evaluation dataset.")
    parser.add_argument("--odam-checkpoint", required=True)
    parser.add_argument("--base-checkpoint", required=True, help="No-ODAM or baseline checkpoint.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = ensure_dir(args.output or str(Path(cfg["output_dir"]) / "odam_diagnosis"))

    odam_ckpt = load_checkpoint(args.odam_checkpoint)
    base_ckpt = load_checkpoint(args.base_checkpoint)
    odam_channels = odam_ckpt.get("channel_names", build_channel_names(odam_ckpt.get("config", cfg)))
    base_channels = base_ckpt.get("channel_names", build_channel_names(base_ckpt.get("config", cfg)))
    if odam_channels != base_channels:
        raise ValueError(f"ODAM and baseline channel names differ: {odam_channels} vs {base_channels}")
    channel_names = odam_channels

    odam_stats = stats_from_checkpoint(odam_ckpt)
    base_stats = stats_from_checkpoint(base_ckpt)
    odam_dataset = NetCDFSequenceDataset(cfg["data"], args.split, channel_names, stats=odam_stats)
    base_dataset = NetCDFSequenceDataset(cfg["data"], args.split, channel_names, stats=base_stats)

    batch_size = args.batch_size or int(cfg["training"]["batch_size"])
    num_workers = int(cfg["data"].get("num_workers", 0))
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    odam_loader = DataLoader(odam_dataset, **loader_kwargs)
    base_loader = DataLoader(base_dataset, **loader_kwargs)

    device = default_device()
    odam_model = model_from_checkpoint(odam_ckpt, cfg["data"], cfg, channel_names).to(device)
    base_model = model_from_checkpoint(base_ckpt, cfg["data"], cfg, channel_names).to(device)
    odam_model.load_state_dict(odam_ckpt["model"])
    base_model.load_state_dict(base_ckpt["model"])
    odam_model.eval()
    base_model.eval()

    pred_len = int(cfg["data"]["pred_len"])
    sst_idx = channel_names.index("sst")
    lead_sse_odam = np.zeros(pred_len, dtype=np.float64)
    lead_sae_odam = np.zeros(pred_len, dtype=np.float64)
    lead_sse_base = np.zeros(pred_len, dtype=np.float64)
    lead_sae_base = np.zeros(pred_len, dtype=np.float64)
    lead_count = np.zeros(pred_len, dtype=np.float64)

    region_names = [
        "all",
        "weak_abs_lt_0.2C",
        "medium_abs_0.2_0.5C",
        "strong_abs_ge_0.5C",
        "front_top20_sst_grad",
        "coastal_proxy",
        "open_ocean_proxy",
    ]
    region_odam = {name: {"sse": 0.0, "sae": 0.0, "count": 0.0} for name in region_names}
    region_base = {name: {"sse": 0.0, "sae": 0.0, "count": 0.0} for name in region_names}

    pixel_sse_odam = None
    pixel_sse_base = None
    pixel_count = None

    grad_bias_odam_sum = 0.0
    grad_bias_base_sum = 0.0
    grad_count = 0.0

    corr_acc = {name: np.zeros((pred_len, 6), dtype=np.float64) for name in DYN_NAMES}

    with torch.no_grad():
        iterator = zip(odam_loader, base_loader)
        for batch_idx, (odam_batch, base_batch) in enumerate(tqdm(iterator, total=len(odam_loader), desc=f"ODAM diagnose {args.split}")):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break

            x_odam = odam_batch["x"].to(device, non_blocking=True)
            x_base = base_batch["x"].to(device, non_blocking=True)
            y = odam_batch["y"].to(device, non_blocking=True)
            mask = odam_batch["mask"].to(device, non_blocking=True)

            pred_odam = odam_model(x_odam)
            pred_base = base_model(x_base)
            err_odam = pred_odam - y
            err_base = pred_base - y
            mask_f = mask.to(dtype=err_odam.dtype)

            last_sst = x_odam[:, -1, sst_idx] * float(odam_stats.std[sst_idx]) + float(odam_stats.mean[sst_idx])
            pers = last_sst[:, None, None, :, :].expand_as(y)

            if pixel_sse_odam is None:
                _, _, _, height, width = y.shape
                shape = (pred_len, height, width)
                pixel_sse_odam = np.zeros(shape, dtype=np.float64)
                pixel_sse_base = np.zeros(shape, dtype=np.float64)
                pixel_count = np.zeros(shape, dtype=np.float64)

            lead_sse_odam += (err_odam.square() * mask_f).sum(dim=(0, 2, 3, 4)).detach().cpu().numpy()
            lead_sae_odam += (err_odam.abs() * mask_f).sum(dim=(0, 2, 3, 4)).detach().cpu().numpy()
            lead_sse_base += (err_base.square() * mask_f).sum(dim=(0, 2, 3, 4)).detach().cpu().numpy()
            lead_sae_base += (err_base.abs() * mask_f).sum(dim=(0, 2, 3, 4)).detach().cpu().numpy()
            lead_count += mask_f.sum(dim=(0, 2, 3, 4)).detach().cpu().numpy()

            pixel_sse_odam += (err_odam.square() * mask_f).sum(dim=(0, 2)).detach().cpu().numpy()
            pixel_sse_base += (err_base.square() * mask_f).sum(dim=(0, 2)).detach().cpu().numpy()
            pixel_count += mask_f.sum(dim=(0, 2)).detach().cpu().numpy()

            grad_truth = grad_mag(y)
            grad_bias_odam = grad_mag(pred_odam) - grad_truth
            grad_bias_base = grad_mag(pred_base) - grad_truth
            grad_bias_odam_sum += float((grad_bias_odam * mask_f).sum().detach().cpu())
            grad_bias_base_sum += float((grad_bias_base * mask_f).sum().detach().cpu())
            grad_count += float(mask_f.sum().detach().cpu())

            regions = build_region_masks(y, mask, pers)
            for name, region in regions.items():
                update_region(region_odam, name, err_odam, region)
                update_region(region_base, name, err_base, region)

            x_raw = denormalize_x(x_odam, odam_stats)
            dyn_last = dynamics_proxy_from_raw_x(x_raw, channel_names)[:, -1]
            update_corr(corr_acc, dyn_last, y - pers, mask)

    lead_rmse_odam = np.sqrt(safe_div(lead_sse_odam, lead_count))
    lead_rmse_base = np.sqrt(safe_div(lead_sse_base, lead_count))
    lead_mae_odam = safe_div(lead_sae_odam, lead_count)
    lead_mae_base = safe_div(lead_sae_base, lead_count)
    lead_rows = []
    for i in range(pred_len):
        lead_rows.append(
            {
                "lead_day": i + 1,
                "odam_rmse_C": lead_rmse_odam[i],
                "base_rmse_C": lead_rmse_base[i],
                "rmse_delta_odam_minus_base": lead_rmse_odam[i] - lead_rmse_base[i],
                "rmse_improvement_vs_base": (lead_rmse_base[i] - lead_rmse_odam[i]) / max(lead_rmse_base[i], 1e-8),
                "odam_mae_C": lead_mae_odam[i],
                "base_mae_C": lead_mae_base[i],
                "mae_delta_odam_minus_base": lead_mae_odam[i] - lead_mae_base[i],
            }
        )
    write_csv(output_dir / "lead_day_odam_vs_base.csv", lead_rows)

    region_rows = finalize_region_rows(region_odam, region_base)
    write_csv(output_dir / "region_odam_vs_base.csv", region_rows)

    corr_rows = finalize_corr(corr_acc)
    write_csv(output_dir / "dynamic_proxy_tendency_correlation.csv", corr_rows)

    spatial_rmse_odam = np.sqrt(safe_div(np.nansum(pixel_sse_odam, axis=0), np.nansum(pixel_count, axis=0)))
    spatial_rmse_base = np.sqrt(safe_div(np.nansum(pixel_sse_base, axis=0), np.nansum(pixel_count, axis=0)))
    spatial_delta = spatial_rmse_odam - spatial_rmse_base
    save_map(output_dir / "spatial_rmse_delta_odam_minus_base.png", spatial_delta, "RMSE delta: ODAM - baseline")
    save_map(output_dir / "spatial_rmse_odam.png", spatial_rmse_odam, "ODAM spatial RMSE", "hot", False)
    save_map(output_dir / "spatial_rmse_base.png", spatial_rmse_base, "Baseline spatial RMSE", "hot", False)

    lead_x = list(range(1, pred_len + 1))
    save_curve(
        output_dir / "lead_day_rmse_odam_vs_base.png",
        lead_x,
        {"ODAM": lead_rmse_odam, "Baseline": lead_rmse_base},
        "Lead-day RMSE: ODAM vs baseline",
        "RMSE (deg C)",
    )
    save_curve(
        output_dir / "lead_day_rmse_delta.png",
        lead_x,
        {"ODAM - baseline": lead_rmse_odam - lead_rmse_base},
        "Lead-day RMSE delta",
        "Delta RMSE (deg C)",
    )

    overall_rmse_odam = float(np.sqrt(np.nansum(lead_sse_odam) / np.nansum(lead_count)))
    overall_rmse_base = float(np.sqrt(np.nansum(lead_sse_base) / np.nansum(lead_count)))
    overall_mae_odam = float(np.nansum(lead_sae_odam) / np.nansum(lead_count))
    overall_mae_base = float(np.nansum(lead_sae_base) / np.nansum(lead_count))
    grad_bias_odam_mean = grad_bias_odam_sum / max(grad_count, 1.0)
    grad_bias_base_mean = grad_bias_base_sum / max(grad_count, 1.0)

    strong_row = next(row for row in region_rows if row["region"] == "strong_abs_ge_0.5C")
    weak_row = next(row for row in region_rows if row["region"] == "weak_abs_lt_0.2C")
    coast_row = next(row for row in region_rows if row["region"] == "coastal_proxy")
    front_row = next(row for row in region_rows if row["region"] == "front_top20_sst_grad")
    best_corr = max(corr_rows, key=lambda row: abs(row["pearson_corr_with_tendency"]) if np.isfinite(row["pearson_corr_with_tendency"]) else -1)

    summary = {
        "split": args.split,
        "num_samples": len(odam_dataset),
        "odam_checkpoint": args.odam_checkpoint,
        "base_checkpoint": args.base_checkpoint,
        "overall": {
            "odam_rmse_C": overall_rmse_odam,
            "base_rmse_C": overall_rmse_base,
            "rmse_delta_odam_minus_base": overall_rmse_odam - overall_rmse_base,
            "odam_mae_C": overall_mae_odam,
            "base_mae_C": overall_mae_base,
            "mae_delta_odam_minus_base": overall_mae_odam - overall_mae_base,
        },
        "gradient": {
            "odam_grad_bias": grad_bias_odam_mean,
            "base_grad_bias": grad_bias_base_mean,
            "grad_bias_delta_odam_minus_base": grad_bias_odam_mean - grad_bias_base_mean,
        },
        "key_regions": {
            "weak_abs_lt_0.2C": weak_row,
            "strong_abs_ge_0.5C": strong_row,
            "front_top20_sst_grad": front_row,
            "coastal_proxy": coast_row,
        },
        "best_dynamic_proxy_correlation": best_corr,
    }
    with open(output_dir / "odam_diagnosis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n========== ODAM 对比诊断总结 ==========")
    print(f"分析集合: {args.split}")
    print(f"样本数: {len(odam_dataset)}")
    print(f"ODAM RMSE: {overall_rmse_odam:.4f} °C, MAE: {overall_mae_odam:.4f} °C")
    print(f"Baseline RMSE: {overall_rmse_base:.4f} °C, MAE: {overall_mae_base:.4f} °C")
    print(f"ODAM - Baseline RMSE: {overall_rmse_odam - overall_rmse_base:+.4f} °C")
    print(f"ODAM 梯度 bias: {grad_bias_odam_mean:.6f}")
    print(f"Baseline 梯度 bias: {grad_bias_base_mean:.6f}")
    print(
        "强变化区 RMSE: "
        f"ODAM={strong_row['odam_rmse_C']:.4f} °C, "
        f"Baseline={strong_row['base_rmse_C']:.4f} °C, "
        f"delta={strong_row['rmse_delta_odam_minus_base']:+.4f} °C"
    )
    print(
        "弱变化区 RMSE: "
        f"ODAM={weak_row['odam_rmse_C']:.4f} °C, "
        f"Baseline={weak_row['base_rmse_C']:.4f} °C, "
        f"delta={weak_row['rmse_delta_odam_minus_base']:+.4f} °C"
    )
    print(
        "近岸 proxy 区 RMSE: "
        f"ODAM={coast_row['odam_rmse_C']:.4f} °C, "
        f"Baseline={coast_row['base_rmse_C']:.4f} °C, "
        f"delta={coast_row['rmse_delta_odam_minus_base']:+.4f} °C"
    )
    print(
        "锋面 proxy 区 RMSE: "
        f"ODAM={front_row['odam_rmse_C']:.4f} °C, "
        f"Baseline={front_row['base_rmse_C']:.4f} °C, "
        f"delta={front_row['rmse_delta_odam_minus_base']:+.4f} °C"
    )
    print(
        "最相关动力学 proxy: "
        f"{best_corr['proxy']} lead day {best_corr['lead_day']} "
        f"corr={best_corr['pearson_corr_with_tendency']:.4f}"
    )
    if overall_rmse_odam < overall_rmse_base:
        print("总体诊断: ODAM 在整体误差上优于 baseline，可以继续加强该方向。")
    elif strong_row["odam_rmse_C"] < strong_row["base_rmse_C"] or front_row["odam_rmse_C"] < front_row["base_rmse_C"]:
        print("总体诊断: ODAM 整体未必占优，但在强变化/锋面区域存在局部潜力，建议改成门控或残差修正模块。")
    else:
        print("总体诊断: 当前 ODAM 未显示稳定收益，建议优先重构动力学 proxy 或加入 mask-aware/gated 机制。")
    print(f"输出目录: {output_dir}")
    print("====================================\n")


if __name__ == "__main__":
    main()

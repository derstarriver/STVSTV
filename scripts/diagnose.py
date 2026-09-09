import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names
from src.stv.engine import _batch_context
from src.stv.model_factory import build_model
from src.stv.utils import attach_runtime_channel_stats, default_device, ensure_dir, load_config


def load_checkpoint(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def tensor_grad_mag(x: torch.Tensor) -> torch.Tensor:
    dx = torch.zeros_like(x)
    dy = torch.zeros_like(x)
    dx[..., 1:-1] = (x[..., 2:] - x[..., :-2]) * 0.5
    dx[..., 0] = x[..., 1] - x[..., 0]
    dx[..., -1] = x[..., -1] - x[..., -2]
    dy[..., 1:-1, :] = (x[..., 2:, :] - x[..., :-2, :]) * 0.5
    dy[..., 0, :] = x[..., 1, :] - x[..., 0, :]
    dy[..., -1, :] = x[..., -1, :] - x[..., -2, :]
    return torch.sqrt(dx.square() + dy.square() + 1e-8)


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


def save_map(
    path: Path,
    data: np.ndarray,
    title: str,
    cmap: str = "viridis",
    center_zero: bool = False,
    vmin: float = None,
    vmax: float = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    masked = np.ma.masked_invalid(data)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    kwargs = {}
    if vmin is not None or vmax is not None:
        kwargs.update(vmin=vmin, vmax=vmax)
    elif center_zero:
        vmax = float(np.nanmax(np.abs(data))) if np.isfinite(data).any() else 1.0
        vmax = max(vmax, 1e-6)
        kwargs.update(vmin=-vmax, vmax=vmax)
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


def array_stats(data: np.ndarray) -> Dict[str, float]:
    values = np.asarray(data, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"min": np.nan, "max": np.nan, "mean": np.nan, "std": np.nan, "p01": np.nan, "p50": np.nan, "p99": np.nan}
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p01": float(np.percentile(values, 1)),
        "p50": float(np.percentile(values, 50)),
        "p99": float(np.percentile(values, 99)),
    }


def update_bin(stats: Dict[str, Dict[str, float]], name: str, err: torch.Tensor, region: torch.Tensor) -> None:
    count = float(region.sum().detach().cpu())
    if count <= 0:
        return
    region_f = region.to(dtype=err.dtype)
    stats[name]["sse"] += float((err.square() * region_f).sum().detach().cpu())
    stats[name]["sae"] += float((err.abs() * region_f).sum().detach().cpu())
    stats[name]["count"] += count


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


def finalize_metric(sse: np.ndarray, sae: np.ndarray, count: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mse = safe_div(sse, count)
    mae = safe_div(sae, count)
    return mse, np.sqrt(mse), mae


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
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
    output_dir = ensure_dir(args.output or str(Path(cfg["output_dir"]) / "diagnosis"))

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

    pred_len = int(cfg["data"]["pred_len"])
    lead_sse = np.zeros(pred_len, dtype=np.float64)
    lead_sae = np.zeros(pred_len, dtype=np.float64)
    lead_count = np.zeros(pred_len, dtype=np.float64)
    pers_sse = np.zeros(pred_len, dtype=np.float64)
    pers_sae = np.zeros(pred_len, dtype=np.float64)

    pixel_sse = pixel_sae = pixel_bias = pixel_count = pers_pixel_sse = None
    grad_sse = 0.0
    grad_bias_sum = 0.0
    grad_count = 0.0
    grad_bias_map = grad_count_map = None
    pred_sum = target_sum = 0.0
    value_count = 0.0

    tendency_bins = {
        "weak_abs_lt_0.2C": {"sse": 0.0, "sae": 0.0, "count": 0.0},
        "medium_abs_0.2_0.5C": {"sse": 0.0, "sae": 0.0, "count": 0.0},
        "strong_abs_ge_0.5C": {"sse": 0.0, "sae": 0.0, "count": 0.0},
        "strong_warming_ge_0.5C": {"sse": 0.0, "sae": 0.0, "count": 0.0},
        "strong_cooling_le_-0.5C": {"sse": 0.0, "sae": 0.0, "count": 0.0},
    }

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"diagnose {args.split}")):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            last_sst = batch.get("last_sst")
            if last_sst is not None:
                last_sst = last_sst.to(device, non_blocking=True)

            if bool(getattr(model, "uses_batch_context", False)):
                pred = model(x, last_sst=last_sst, batch_context=_batch_context(batch, device))
            else:
                pred = model(x, last_sst=last_sst)
            pred = pred["pred"] if isinstance(pred, dict) else pred
            pred_metric, y_metric, last_sst_metric = restore_sst_for_metrics(batch, pred, y, last_sst, device)
            err = pred_metric - y_metric
            mask_f = mask.to(dtype=err.dtype)
            pers = last_sst_metric[:, None].expand_as(y_metric)
            pers_err = pers - y_metric

            if pixel_sse is None:
                _, _, _, height, width = y_metric.shape
                shape = (pred_len, height, width)
                pixel_sse = np.zeros(shape, dtype=np.float64)
                pixel_sae = np.zeros(shape, dtype=np.float64)
                pixel_bias = np.zeros(shape, dtype=np.float64)
                pixel_count = np.zeros(shape, dtype=np.float64)
                pers_pixel_sse = np.zeros(shape, dtype=np.float64)
                grad_bias_map = np.zeros(shape, dtype=np.float64)
                grad_count_map = np.zeros(shape, dtype=np.float64)

            lead_sse += (err.square() * mask_f).sum(dim=(0, 2, 3, 4)).detach().cpu().numpy()
            lead_sae += (err.abs() * mask_f).sum(dim=(0, 2, 3, 4)).detach().cpu().numpy()
            lead_count += mask_f.sum(dim=(0, 2, 3, 4)).detach().cpu().numpy()
            pers_sse += (pers_err.square() * mask_f).sum(dim=(0, 2, 3, 4)).detach().cpu().numpy()
            pers_sae += (pers_err.abs() * mask_f).sum(dim=(0, 2, 3, 4)).detach().cpu().numpy()

            pixel_sse += (err.square() * mask_f).sum(dim=(0, 2)).detach().cpu().numpy()
            pixel_sae += (err.abs() * mask_f).sum(dim=(0, 2)).detach().cpu().numpy()
            pixel_bias += (err * mask_f).sum(dim=(0, 2)).detach().cpu().numpy()
            pixel_count += mask_f.sum(dim=(0, 2)).detach().cpu().numpy()
            pers_pixel_sse += (pers_err.square() * mask_f).sum(dim=(0, 2)).detach().cpu().numpy()

            pred_sum += float((pred_metric * mask_f).sum().detach().cpu())
            target_sum += float((y_metric * mask_f).sum().detach().cpu())
            value_count += float(mask_f.sum().detach().cpu())

            grad_pred = tensor_grad_mag(pred_metric)
            grad_truth = tensor_grad_mag(y_metric)
            grad_diff = grad_pred - grad_truth
            grad_sse += float((grad_diff.square() * mask_f).sum().detach().cpu())
            grad_bias_sum += float((grad_diff * mask_f).sum().detach().cpu())
            grad_count += float(mask_f.sum().detach().cpu())
            grad_bias_map += (grad_diff * mask_f).sum(dim=(0, 2)).detach().cpu().numpy()
            grad_count_map += mask_f.sum(dim=(0, 2)).detach().cpu().numpy()

            tendency = y_metric - pers
            abs_tendency = tendency.abs()
            valid = mask > 0
            update_bin(tendency_bins, "weak_abs_lt_0.2C", err, valid & (abs_tendency < 0.2))
            update_bin(tendency_bins, "medium_abs_0.2_0.5C", err, valid & (abs_tendency >= 0.2) & (abs_tendency < 0.5))
            update_bin(tendency_bins, "strong_abs_ge_0.5C", err, valid & (abs_tendency >= 0.5))
            update_bin(tendency_bins, "strong_warming_ge_0.5C", err, valid & (tendency >= 0.5))
            update_bin(tendency_bins, "strong_cooling_le_-0.5C", err, valid & (tendency <= -0.5))

    lead_mse, lead_rmse, lead_mae = finalize_metric(lead_sse, lead_sae, lead_count)
    pers_mse, pers_rmse, pers_mae = finalize_metric(pers_sse, pers_sae, lead_count)
    overall_mse = float(np.nansum(lead_sse) / np.nansum(lead_count))
    overall_mae = float(np.nansum(lead_sae) / np.nansum(lead_count))
    overall_rmse = float(np.sqrt(overall_mse))
    pers_overall_mse = float(np.nansum(pers_sse) / np.nansum(lead_count))
    pers_overall_mae = float(np.nansum(pers_sae) / np.nansum(lead_count))
    pers_overall_rmse = float(np.sqrt(pers_overall_mse))
    overall_improve = (pers_overall_rmse - overall_rmse) / max(pers_overall_rmse, 1e-8)

    pixel_mse, pixel_rmse, pixel_mae = finalize_metric(pixel_sse, pixel_sae, pixel_count)
    pixel_bias_mean = safe_div(pixel_bias, pixel_count)
    pers_pixel_rmse = np.sqrt(safe_div(pers_pixel_sse, pixel_count))
    improve_map = safe_div(pers_pixel_rmse - pixel_rmse, pers_pixel_rmse)
    grad_bias_mean_map = safe_div(grad_bias_map, grad_count_map)

    lead_rows = []
    for i in range(pred_len):
        lead_rows.append(
            {
                "lead_day": i + 1,
                "model_mse": lead_mse[i],
                "model_rmse_C": lead_rmse[i],
                "model_mae_C": lead_mae[i],
                "persistence_mse": pers_mse[i],
                "persistence_rmse_C": pers_rmse[i],
                "persistence_mae_C": pers_mae[i],
                "rmse_improvement": (pers_rmse[i] - lead_rmse[i]) / max(pers_rmse[i], 1e-8),
            }
        )
    write_csv(output_dir / "lead_day_metrics.csv", lead_rows)

    tendency_rows = []
    for name, values in tendency_bins.items():
        count = values["count"]
        mse = values["sse"] / count if count > 0 else np.nan
        mae = values["sae"] / count if count > 0 else np.nan
        tendency_rows.append({"bin": name, "count": count, "mse": mse, "rmse_C": float(np.sqrt(mse)) if np.isfinite(mse) else np.nan, "mae_C": mae})
    write_csv(output_dir / "tendency_bin_metrics.csv", tendency_rows)

    metrics = {
        "split": args.split,
        "num_samples": len(dataset),
        "overall": {
            "model_mse": overall_mse,
            "model_rmse_C": overall_rmse,
            "model_mae_C": overall_mae,
            "persistence_mse": pers_overall_mse,
            "persistence_rmse_C": pers_overall_rmse,
            "persistence_mae_C": pers_overall_mae,
            "rmse_improvement": overall_improve,
            "mean_pred_C": pred_sum / max(value_count, 1.0),
            "mean_target_C": target_sum / max(value_count, 1.0),
        },
        "gradient": {"grad_rmse": float(np.sqrt(grad_sse / max(grad_count, 1.0))), "grad_bias": float(grad_bias_sum / max(grad_count, 1.0))},
        "best_lead_day": int(np.nanargmin(lead_rmse) + 1),
        "worst_lead_day": int(np.nanargmax(lead_rmse) + 1),
        "lead_day": lead_rows,
        "tendency_bins": tendency_rows,
    }
    with open(output_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    aggregate_rmse = np.sqrt(safe_div(np.nansum(pixel_sse, axis=0), np.nansum(pixel_count, axis=0)))
    aggregate_mae = safe_div(np.nansum(pixel_sae, axis=0), np.nansum(pixel_count, axis=0))
    aggregate_bias = safe_div(np.nansum(pixel_bias, axis=0), np.nansum(pixel_count, axis=0))
    aggregate_improve = safe_div(
        np.sqrt(safe_div(np.nansum(pers_pixel_sse, axis=0), np.nansum(pixel_count, axis=0))) - aggregate_rmse,
        np.sqrt(safe_div(np.nansum(pers_pixel_sse, axis=0), np.nansum(pixel_count, axis=0))),
    )
    aggregate_grad_bias = safe_div(np.nansum(grad_bias_map, axis=0), np.nansum(grad_count_map, axis=0))

    save_map(output_dir / "spatial_rmse_map.png", aggregate_rmse, "Spatial RMSE (deg C)", "hot")
    save_map(output_dir / "spatial_mae_map.png", aggregate_mae, "Spatial MAE (deg C)", "magma")
    save_map(output_dir / "spatial_bias_map.png", aggregate_bias, "Spatial Bias: pred - truth (deg C)", "coolwarm", True)
    save_map(output_dir / "spatial_improvement_map.png", aggregate_improve, "RMSE improvement vs persistence", "coolwarm", True)
    save_map(output_dir / "gradient_bias_map.png", aggregate_grad_bias, "Gradient bias: |grad pred|-|grad truth|", "coolwarm", True, vmin=-1.0, vmax=1.0)

    lead_x = list(range(1, pred_len + 1))
    save_curve(output_dir / "lead_day_rmse_curve.png", lead_x, {"model": lead_rmse, "persistence": pers_rmse}, "Lead-day RMSE", "RMSE (deg C)")
    save_curve(output_dir / "lead_day_mae_curve.png", lead_x, {"model": lead_mae, "persistence": pers_mae}, "Lead-day MAE", "MAE (deg C)")

    gradient_map_stats = {"aggregate": array_stats(aggregate_grad_bias)}
    selected_days = sorted(set([0, pred_len // 2, pred_len - 1]))
    for lead_idx in selected_days:
        save_map(output_dir / f"spatial_rmse_day{lead_idx + 1}.png", pixel_rmse[lead_idx], f"Spatial RMSE day {lead_idx + 1} (deg C)", "hot")
        save_map(output_dir / f"spatial_improvement_day{lead_idx + 1}.png", improve_map[lead_idx], f"RMSE improvement vs persistence day {lead_idx + 1}", "coolwarm", True)
        save_map(output_dir / f"gradient_bias_day{lead_idx + 1}.png", grad_bias_mean_map[lead_idx], f"Gradient bias day {lead_idx + 1}", "coolwarm", True, vmin=-1.0, vmax=1.0)
        gradient_map_stats[f"day{lead_idx + 1}"] = array_stats(grad_bias_mean_map[lead_idx])
    with open(output_dir / "gradient_map_stats.json", "w", encoding="utf-8") as f:
        json.dump(gradient_map_stats, f, indent=2)

    labels = [row["bin"] for row in tendency_rows]
    values = [row["rmse_C"] for row in tendency_rows]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    ax.bar(range(len(labels)), values)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("RMSE (deg C)")
    ax.set_title("RMSE by SST tendency bin")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "tendency_bin_rmse.png")
    plt.close(fig)

    strong_row = next(row for row in tendency_rows if row["bin"] == "strong_abs_ge_0.5C")
    weak_row = next(row for row in tendency_rows if row["bin"] == "weak_abs_lt_0.2C")
    print("\n========== 误差诊断总结 ==========")
    print(f"分析集合: {args.split}")
    print(f"样本数: {len(dataset)}")
    print(f"模型整体 RMSE: {overall_rmse:.4f} °C, MAE: {overall_mae:.4f} °C")
    print(f"Persistence RMSE: {pers_overall_rmse:.4f} °C, MAE: {pers_overall_mae:.4f} °C")
    print(f"相对 Persistence 的 RMSE 改善率: {overall_improve * 100:.2f}%")
    print(f"平均预测/真实 SST: {metrics['overall']['mean_pred_C']:.4f} / {metrics['overall']['mean_target_C']:.4f} °C")
    print(f"最佳 lead day: day {metrics['best_lead_day']} ({np.nanmin(lead_rmse):.4f} °C)")
    print(f"最差 lead day: day {metrics['worst_lead_day']} ({np.nanmax(lead_rmse):.4f} °C)")
    print(f"梯度 bias: {metrics['gradient']['grad_bias']:.6f}")
    if metrics["gradient"]["grad_bias"] < 0:
        print("梯度诊断: 预测梯度整体偏弱，模型存在一定平滑锋面/细节的倾向。")
    else:
        print("梯度诊断: 预测梯度整体不弱于真实场，需检查是否存在局地噪声或过强梯度。")
    if np.isfinite(strong_row["rmse_C"]) and np.isfinite(weak_row["rmse_C"]):
        print(f"弱变化区 RMSE: {weak_row['rmse_C']:.4f} °C")
        print(f"强变化区 RMSE: {strong_row['rmse_C']:.4f} °C")
        if strong_row["rmse_C"] > weak_row["rmse_C"] * 1.5:
            print("强变化诊断: 强升温/降温区域误差明显更高，模型对突变过程仍偏保守。")
    print(f"诊断输出目录: {output_dir}")
    print("==================================\n")


if __name__ == "__main__":
    main()

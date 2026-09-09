import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable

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
from src.stv.model_factory import build_model
from src.stv.utils import attach_runtime_channel_stats, default_device, ensure_dir, load_config


def load_checkpoint(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def write_csv(path: Path, rows: Iterable[Dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(num, np.nan, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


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
        limit = float(np.nanmax(np.abs(data))) if np.isfinite(data).any() else 1.0
        kwargs.update(vmin=-max(limit, 1e-6), vmax=max(limit, 1e-6))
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


def empty_corr_acc() -> Dict[str, float]:
    return {"count": 0.0, "sum_x": 0.0, "sum_y": 0.0, "sum_x2": 0.0, "sum_y2": 0.0, "sum_xy": 0.0}


def update_corr_acc(acc: Dict[str, float], x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> None:
    mask_f = mask.to(dtype=x.dtype)
    count = float(mask_f.sum().detach().cpu())
    if count <= 0:
        return
    acc["count"] += count
    acc["sum_x"] += float((x * mask_f).sum().detach().cpu())
    acc["sum_y"] += float((y * mask_f).sum().detach().cpu())
    acc["sum_x2"] += float((x.square() * mask_f).sum().detach().cpu())
    acc["sum_y2"] += float((y.square() * mask_f).sum().detach().cpu())
    acc["sum_xy"] += float((x * y * mask_f).sum().detach().cpu())


def finalize_corr(acc: Dict[str, float]) -> float:
    n = acc["count"]
    if n <= 1:
        return np.nan
    cov = acc["sum_xy"] - acc["sum_x"] * acc["sum_y"] / n
    var_x = acc["sum_x2"] - acc["sum_x"] * acc["sum_x"] / n
    var_y = acc["sum_y2"] - acc["sum_y"] * acc["sum_y"] / n
    den = np.sqrt(max(var_x, 0.0) * max(var_y, 0.0))
    return float(cov / den) if den > 1e-12 else np.nan


def empty_region_acc() -> Dict[str, float]:
    return {
        "count": 0.0,
        "gate_sum": 0.0,
        "gate_sq_sum": 0.0,
        "dyn_abs_sum": 0.0,
        "dyn_sq_sum": 0.0,
        "contrib_abs_sum": 0.0,
        "contrib_sq_sum": 0.0,
        "same_sign_count": 0.0,
        "corr": empty_corr_acc(),
    }


def update_region_acc(
    acc: Dict[str, float],
    gate: torch.Tensor,
    dyn_delta: torch.Tensor,
    contribution: torch.Tensor,
    tendency: torch.Tensor,
    region: torch.Tensor,
) -> None:
    count = float(region.sum().detach().cpu())
    if count <= 0:
        return
    region_f = region.to(dtype=gate.dtype)
    acc["count"] += count
    acc["gate_sum"] += float((gate * region_f).sum().detach().cpu())
    acc["gate_sq_sum"] += float((gate.square() * region_f).sum().detach().cpu())
    acc["dyn_abs_sum"] += float((dyn_delta.abs() * region_f).sum().detach().cpu())
    acc["dyn_sq_sum"] += float((dyn_delta.square() * region_f).sum().detach().cpu())
    acc["contrib_abs_sum"] += float((contribution.abs() * region_f).sum().detach().cpu())
    acc["contrib_sq_sum"] += float((contribution.square() * region_f).sum().detach().cpu())
    sign_valid = region & (tendency.abs() > 1e-6) & (contribution.abs() > 1e-6)
    acc["same_sign_count"] += float(((tendency * contribution) > 0).logical_and(sign_valid).sum().detach().cpu())
    update_corr_acc(acc["corr"], contribution, tendency, region)


def finalize_region(name: str, acc: Dict[str, float]) -> Dict[str, float]:
    count = acc["count"]
    gate_mean = acc["gate_sum"] / count if count > 0 else np.nan
    gate_var = acc["gate_sq_sum"] / count - gate_mean * gate_mean if count > 0 else np.nan
    return {
        "region": name,
        "count": count,
        "gate_mean": gate_mean,
        "gate_std": float(np.sqrt(max(gate_var, 0.0))) if np.isfinite(gate_var) else np.nan,
        "dyn_delta_abs_mean_C": acc["dyn_abs_sum"] / count if count > 0 else np.nan,
        "dyn_delta_rms_C": float(np.sqrt(acc["dyn_sq_sum"] / count)) if count > 0 else np.nan,
        "contribution_abs_mean_C": acc["contrib_abs_sum"] / count if count > 0 else np.nan,
        "contribution_rms_C": float(np.sqrt(acc["contrib_sq_sum"] / count)) if count > 0 else np.nan,
        "contribution_tendency_corr": finalize_corr(acc["corr"]),
        "same_sign_ratio": acc["same_sign_count"] / count if count > 0 else np.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if cfg["model"].get("prediction_mode") not in {"gated_residual", "signed_gated_residual"} or not cfg["model"].get("use_dynamics", False):
        raise ValueError("diagnose_odam_internal.py requires prediction_mode=gated_residual/signed_gated_residual and use_dynamics=true.")

    ckpt = load_checkpoint(args.checkpoint)
    channel_names = ckpt.get("channel_names", build_channel_names(cfg))
    stats = ChannelStats(
        mean=np.asarray(ckpt["stats_mean"], dtype=np.float32),
        std=np.asarray(ckpt["stats_std"], dtype=np.float32),
    )
    attach_runtime_channel_stats(cfg, channel_names, stats)
    output_dir = ensure_dir(args.output or str(Path(cfg["output_dir"]) / "odam_internal_diagnosis"))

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
    lead_regions = [empty_region_acc() for _ in range(pred_len)]
    regions = {
        "all": empty_region_acc(),
        "weak_abs_lt_0.2C": empty_region_acc(),
        "medium_abs_0.2_0.5C": empty_region_acc(),
        "strong_abs_ge_0.5C": empty_region_acc(),
        "strong_warming_ge_0.5C": empty_region_acc(),
        "strong_cooling_le_-0.5C": empty_region_acc(),
    }
    signed_regions = None
    if cfg["model"].get("prediction_mode") == "signed_gated_residual":
        signed_regions = {
            "warm": {name: empty_region_acc() for name in regions},
            "cool": {name: empty_region_acc() for name in regions},
        }

    gate_sum = gate_count = contrib_sum = contrib_abs_sum = dyn_abs_sum = None
    contrib_tendency_num = contrib_tendency_count = None

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"diagnose ODAM internal {args.split}")):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break

            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            last_sst = batch["last_sst"].to(device, non_blocking=True)

            out = model(x, last_sst=last_sst, return_components=True)
            gate = out["gate"]
            dyn_delta = out["dyn_delta"]
            contribution = out["odam_contribution"]
            tendency = y - last_sst[:, None].expand_as(y)
            valid = mask > 0

            if gate_sum is None:
                _, _, _, height, width = gate.shape
                shape = (pred_len, height, width)
                gate_sum = np.zeros(shape, dtype=np.float64)
                gate_count = np.zeros(shape, dtype=np.float64)
                contrib_sum = np.zeros(shape, dtype=np.float64)
                contrib_abs_sum = np.zeros(shape, dtype=np.float64)
                dyn_abs_sum = np.zeros(shape, dtype=np.float64)
                contrib_tendency_num = np.zeros(shape, dtype=np.float64)
                contrib_tendency_count = np.zeros(shape, dtype=np.float64)

            mask_f = mask.to(dtype=gate.dtype)
            gate_sum += (gate * mask_f).sum(dim=(0, 2)).detach().cpu().numpy()
            gate_count += mask_f.sum(dim=(0, 2)).detach().cpu().numpy()
            contrib_sum += (contribution * mask_f).sum(dim=(0, 2)).detach().cpu().numpy()
            contrib_abs_sum += (contribution.abs() * mask_f).sum(dim=(0, 2)).detach().cpu().numpy()
            dyn_abs_sum += (dyn_delta.abs() * mask_f).sum(dim=(0, 2)).detach().cpu().numpy()
            contrib_tendency_num += ((contribution * tendency) > 0).to(dtype=gate.dtype).mul(mask_f).sum(dim=(0, 2)).detach().cpu().numpy()
            contrib_tendency_count += mask_f.sum(dim=(0, 2)).detach().cpu().numpy()

            update_region_acc(regions["all"], gate, dyn_delta, contribution, tendency, valid)
            abs_tendency = tendency.abs()
            update_region_acc(regions["weak_abs_lt_0.2C"], gate, dyn_delta, contribution, tendency, valid & (abs_tendency < 0.2))
            update_region_acc(regions["medium_abs_0.2_0.5C"], gate, dyn_delta, contribution, tendency, valid & (abs_tendency >= 0.2) & (abs_tendency < 0.5))
            update_region_acc(regions["strong_abs_ge_0.5C"], gate, dyn_delta, contribution, tendency, valid & (abs_tendency >= 0.5))
            update_region_acc(regions["strong_warming_ge_0.5C"], gate, dyn_delta, contribution, tendency, valid & (tendency >= 0.5))
            update_region_acc(regions["strong_cooling_le_-0.5C"], gate, dyn_delta, contribution, tendency, valid & (tendency <= -0.5))

            if signed_regions is not None:
                warm_gate = out["warm_gate"]
                cool_gate = out["cool_gate"]
                warm_amp = out["warm_amp"]
                cool_amp = out["cool_amp"]
                warm_contribution = out["warm_contribution"]
                signed_cool_contribution = -out["cool_contribution"]
                region_masks = {
                    "all": valid,
                    "weak_abs_lt_0.2C": valid & (abs_tendency < 0.2),
                    "medium_abs_0.2_0.5C": valid & (abs_tendency >= 0.2) & (abs_tendency < 0.5),
                    "strong_abs_ge_0.5C": valid & (abs_tendency >= 0.5),
                    "strong_warming_ge_0.5C": valid & (tendency >= 0.5),
                    "strong_cooling_le_-0.5C": valid & (tendency <= -0.5),
                }
                for name, region_mask in region_masks.items():
                    update_region_acc(signed_regions["warm"][name], warm_gate, warm_amp, warm_contribution, tendency, region_mask)
                    update_region_acc(signed_regions["cool"][name], cool_gate, cool_amp, signed_cool_contribution, tendency, region_mask)

            for lead_idx in range(pred_len):
                update_region_acc(
                    lead_regions[lead_idx],
                    gate[:, lead_idx : lead_idx + 1],
                    dyn_delta[:, lead_idx : lead_idx + 1],
                    contribution[:, lead_idx : lead_idx + 1],
                    tendency[:, lead_idx : lead_idx + 1],
                    valid[:, lead_idx : lead_idx + 1],
                )

    lead_rows = []
    for lead_idx, acc in enumerate(lead_regions):
        row = finalize_region(f"day{lead_idx + 1}", acc)
        row["lead_day"] = lead_idx + 1
        lead_rows.append(row)
    write_csv(output_dir / "odam_lead_day_metrics.csv", lead_rows)

    region_rows = [finalize_region(name, acc) for name, acc in regions.items()]
    write_csv(output_dir / "odam_region_metrics.csv", region_rows)
    signed_region_rows = []
    if signed_regions is not None:
        for branch, branch_regions in signed_regions.items():
            for name, acc in branch_regions.items():
                row = finalize_region(name, acc)
                row["branch"] = branch
                signed_region_rows.append(row)
        write_csv(output_dir / "odam_signed_region_metrics.csv", signed_region_rows)

    gate_mean = safe_div(gate_sum, gate_count)
    contrib_mean = safe_div(contrib_sum, gate_count)
    contrib_abs_mean = safe_div(contrib_abs_sum, gate_count)
    dyn_abs_mean = safe_div(dyn_abs_sum, gate_count)
    same_sign_ratio_map = safe_div(contrib_tendency_num, contrib_tendency_count)

    aggregate_gate = safe_div(np.nansum(gate_sum, axis=0), np.nansum(gate_count, axis=0))
    aggregate_contrib = safe_div(np.nansum(contrib_sum, axis=0), np.nansum(gate_count, axis=0))
    aggregate_abs_contrib = safe_div(np.nansum(contrib_abs_sum, axis=0), np.nansum(gate_count, axis=0))
    aggregate_dyn_abs = safe_div(np.nansum(dyn_abs_sum, axis=0), np.nansum(gate_count, axis=0))
    aggregate_same_sign = safe_div(np.nansum(contrib_tendency_num, axis=0), np.nansum(contrib_tendency_count, axis=0))

    save_map(output_dir / "gate_mean_map.png", aggregate_gate, "ODAM gate mean", "viridis", vmin=0.0, vmax=1.0)
    save_map(output_dir / "contribution_mean_map.png", aggregate_contrib, "ODAM contribution mean (deg C)", "coolwarm", center_zero=True)
    save_map(output_dir / "contribution_abs_mean_map.png", aggregate_abs_contrib, "ODAM abs contribution mean (deg C)", "magma")
    save_map(output_dir / "dyn_delta_abs_mean_map.png", aggregate_dyn_abs, "ODAM dyn_delta abs mean (deg C)", "magma")
    save_map(output_dir / "contribution_same_sign_map.png", aggregate_same_sign, "ODAM contribution same-sign ratio", "viridis", vmin=0.0, vmax=1.0)

    selected_days = sorted(set([0, pred_len // 2, pred_len - 1]))
    map_stats = {
        "aggregate_gate": array_stats(aggregate_gate),
        "aggregate_contribution": array_stats(aggregate_contrib),
        "aggregate_abs_contribution": array_stats(aggregate_abs_contrib),
        "aggregate_dyn_abs": array_stats(aggregate_dyn_abs),
        "aggregate_same_sign": array_stats(aggregate_same_sign),
    }
    for lead_idx in selected_days:
        day = lead_idx + 1
        save_map(output_dir / f"gate_mean_day{day}.png", gate_mean[lead_idx], f"ODAM gate mean day {day}", "viridis", vmin=0.0, vmax=1.0)
        save_map(output_dir / f"contribution_mean_day{day}.png", contrib_mean[lead_idx], f"ODAM contribution mean day {day} (deg C)", "coolwarm", center_zero=True)
        save_map(output_dir / f"contribution_abs_mean_day{day}.png", contrib_abs_mean[lead_idx], f"ODAM abs contribution day {day} (deg C)", "magma")
        save_map(output_dir / f"same_sign_day{day}.png", same_sign_ratio_map[lead_idx], f"ODAM same-sign ratio day {day}", "viridis", vmin=0.0, vmax=1.0)
        map_stats[f"day{day}_gate"] = array_stats(gate_mean[lead_idx])
        map_stats[f"day{day}_contribution"] = array_stats(contrib_mean[lead_idx])
        map_stats[f"day{day}_abs_contribution"] = array_stats(contrib_abs_mean[lead_idx])
        map_stats[f"day{day}_same_sign"] = array_stats(same_sign_ratio_map[lead_idx])

    lead_x = [row["lead_day"] for row in lead_rows]
    save_curve(
        output_dir / "odam_gate_curve.png",
        lead_x,
        {"gate_mean": [row["gate_mean"] for row in lead_rows]},
        "ODAM gate by lead day",
        "Gate mean",
    )
    save_curve(
        output_dir / "odam_contribution_curve.png",
        lead_x,
        {
            "abs_contribution": [row["contribution_abs_mean_C"] for row in lead_rows],
            "abs_dyn_delta": [row["dyn_delta_abs_mean_C"] for row in lead_rows],
        },
        "ODAM correction magnitude by lead day",
        "Mean absolute value (deg C)",
    )
    save_curve(
        output_dir / "odam_corr_curve.png",
        lead_x,
        {"contribution_tendency_corr": [row["contribution_tendency_corr"] for row in lead_rows]},
        "ODAM contribution vs true tendency",
        "Pearson correlation",
    )

    summary = {
        "split": args.split,
        "num_samples": len(dataset),
        "checkpoint": args.checkpoint,
        "config": args.config,
        "overall": region_rows[0],
        "regions": region_rows,
        "signed_regions": signed_region_rows,
        "lead_day": lead_rows,
        "map_stats": map_stats,
    }
    with open(output_dir / "odam_internal_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(output_dir / "odam_map_stats.json", "w", encoding="utf-8") as f:
        json.dump(map_stats, f, indent=2)

    strong = next(row for row in region_rows if row["region"] == "strong_abs_ge_0.5C")
    weak = next(row for row in region_rows if row["region"] == "weak_abs_lt_0.2C")
    best_corr = max(lead_rows, key=lambda row: -np.inf if np.isnan(row["contribution_tendency_corr"]) else row["contribution_tendency_corr"])
    worst_corr = min(lead_rows, key=lambda row: np.inf if np.isnan(row["contribution_tendency_corr"]) else row["contribution_tendency_corr"])

    print("\n========== ODAM 内部诊断总结 ==========")
    print(f"分析集合: {args.split}")
    print(f"样本数: {len(dataset)}")
    print(f"整体 gate 均值: {region_rows[0]['gate_mean']:.4f}, std: {region_rows[0]['gate_std']:.4f}")
    print(f"整体 |dyn_delta| 均值: {region_rows[0]['dyn_delta_abs_mean_C']:.4f} °C")
    print(f"整体 |gate * dyn_delta| 均值: {region_rows[0]['contribution_abs_mean_C']:.4f} °C")
    print(f"整体 contribution 与真实 tendency 相关: {region_rows[0]['contribution_tendency_corr']:.4f}")
    print(f"整体修正方向一致率: {region_rows[0]['same_sign_ratio']:.4f}")
    print(f"弱变化区 gate/|贡献|/相关: {weak['gate_mean']:.4f} / {weak['contribution_abs_mean_C']:.4f} °C / {weak['contribution_tendency_corr']:.4f}")
    print(f"强变化区 gate/|贡献|/相关: {strong['gate_mean']:.4f} / {strong['contribution_abs_mean_C']:.4f} °C / {strong['contribution_tendency_corr']:.4f}")
    print(f"最高相关 lead day: day {best_corr['lead_day']} ({best_corr['contribution_tendency_corr']:.4f})")
    print(f"最低相关 lead day: day {worst_corr['lead_day']} ({worst_corr['contribution_tendency_corr']:.4f})")
    if strong["gate_mean"] <= weak["gate_mean"] * 1.05:
        print("诊断建议: 强变化区 gate 没有明显高于弱变化区，下一步优先改 gate 输入或 gate 结构。")
    elif strong["contribution_tendency_corr"] < 0.1:
        print("诊断建议: gate 已有区分度，但 ODAM 修正与真实变化相关偏弱，下一步优先改 dyn_delta/proxy 表达。")
    elif strong["contribution_abs_mean_C"] < 0.05:
        print("诊断建议: ODAM 修正方向有信息但幅度偏小，可考虑提高 dyn_delta_scale 或增加轻量 tendency 约束。")
    else:
        print("诊断建议: ODAM 已在强变化区产生有效修正，下一步可重点优化长 lead day 或强变化 loss。")
    print(f"诊断输出目录: {output_dir}")
    print("======================================\n")


if __name__ == "__main__":
    main()

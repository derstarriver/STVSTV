from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.amp_mechanism.train_future_proxy_predictor import FutureProxyPredictor  # noqa: E402
from src.stv.data import ChannelStats, NetCDFSequenceDataset, build_channel_names  # noqa: E402
from src.stv.engine import make_loss  # noqa: E402
from src.stv.model_factory import build_model  # noqa: E402
from src.stv.utils import attach_runtime_channel_stats, default_device, ensure_dir, load_config  # noqa: E402


EVENT_TYPES = ("all", "strong_abs", "strong_warming", "strong_cooling")


def load_checkpoint(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def loss_kwargs(cfg: dict) -> dict:
    training = cfg["training"]
    return {
        "mae_weight": float(training.get("loss_mae_weight", 0.0)),
        "tendency_weight": float(training.get("tendency_loss_weight", 0.0)),
        "tendency_threshold": float(training.get("tendency_loss_threshold", 0.5)),
        "gradient_weight": float(training.get("gradient_loss_weight", 0.0)),
        "signed_odam_reg_weight": float(training.get("signed_odam_reg_weight", 0.0)),
        "weak_contribution_weight": float(training.get("weak_contribution_weight", 0.0)),
        "signed_odam_threshold": float(training.get("signed_odam_threshold", 0.5)),
        "weak_tendency_threshold": float(training.get("weak_tendency_threshold", 0.2)),
        "amplitude_loss_weight": float(training.get("amplitude_loss_weight", 0.0)),
        "amplitude_loss_threshold": float(training.get("amplitude_loss_threshold", 0.5)),
        "weak_amplitude_suppression_weight": float(training.get("weak_amplitude_suppression_weight", 0.0)),
        "weak_amplitude_threshold": float(training.get("weak_amplitude_threshold", 0.2)),
        "cooling_gate_supervision_weight": 0.0,
        "cooling_gate_threshold": float(training.get("cooling_gate_threshold", 0.5)),
        "cooling_warming_protection_weight": 0.0,
    }


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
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


def finalize_acc(acc: Dict[str, float], total_sse: Optional[float] = None) -> Dict[str, float]:
    count = acc["count"]
    sse = acc["sse"]
    same = acc["same_sign"]
    out = {
        "count": count,
        "mse": sse / count if count > 0 else float("nan"),
        "rmse_C": math.sqrt(sse / count) if count > 0 else float("nan"),
        "mae_C": acc["sae"] / count if count > 0 else float("nan"),
        "amp_ratio": acc["pred_abs"] / acc["true_abs"] if acc["true_abs"] > 0 else float("nan"),
        "same_sign_ratio": same / count if count > 0 else float("nan"),
        "under_amp_given_same_sign": acc["under_amp_same_sign"] / same if same > 0 else float("nan"),
        "over_amp_given_same_sign": acc["over_amp_same_sign"] / same if same > 0 else float("nan"),
        "mean_true_abs_tendency_C": acc["true_abs"] / count if count > 0 else float("nan"),
        "mean_pred_abs_tendency_C": acc["pred_abs"] / count if count > 0 else float("nan"),
    }
    if total_sse is not None:
        out["sse_fraction"] = sse / total_sse if total_sse > 0 else float("nan")
    return out


def event_region(event_type: str, valid: np.ndarray, true_tendency: np.ndarray, threshold: float) -> np.ndarray:
    if event_type == "all":
        return valid
    if event_type == "strong_abs":
        return valid & (np.abs(true_tendency) >= threshold)
    if event_type == "strong_warming":
        return valid & (true_tendency >= threshold)
    if event_type == "strong_cooling":
        return valid & (true_tendency <= -threshold)
    raise ValueError(f"Unsupported event type: {event_type}")


def restore_sst_for_metrics(
    batch: Dict[str, torch.Tensor],
    pred: torch.Tensor,
    target: torch.Tensor,
    last_sst: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if "target_climatology" not in batch:
        return pred, target, last_sst
    target_clim = batch["target_climatology"].to(device, non_blocking=True)
    last_clim = batch["last_sst_climatology"].to(device, non_blocking=True)
    return pred + target_clim, target + target_clim, last_sst + last_clim


def batch_context_with_future(batch: Dict[str, torch.Tensor], future_forcing: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
    keys = ("target_doy_sin", "target_doy_cos", "target_month_sin", "target_month_cos", "lead_norm")
    context = {key: batch[key].to(device, non_blocking=True) for key in keys if key in batch}
    context["future_forcing"] = future_forcing
    return context


def build_proxy_predictor(proxy_cfg: dict, proxy_ckpt: dict, channel_names: Sequence[str], proxy_names: Sequence[str]) -> FutureProxyPredictor:
    model_cfg = proxy_cfg.get("model", {}).get("future_proxy_predictor", {})
    target_leads = proxy_ckpt.get("target_leads", model_cfg.get("target_leads", [1, 2, 3, 4, 5]))
    return FutureProxyPredictor(
        in_channels=len(channel_names),
        out_channels=len(proxy_names),
        target_len=len(target_leads),
        base_dim=int(model_cfg.get("base_dim", 24)),
        head_hidden_dim=int(model_cfg.get("head_hidden_dim", 48)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        temporal_modes=list(model_cfg.get("temporal_modes", ["mean_last", "convgru", "convgru"])),
    )


def sst_input_from_proxy_batch(
    x: torch.Tensor,
    proxy_channel_names: Sequence[str],
    proxy_input_mean: torch.Tensor,
    proxy_input_std: torch.Tensor,
    sst_mean: float,
    sst_std: float,
) -> torch.Tensor:
    sst_idx = list(proxy_channel_names).index("sst")
    sst_proxy_norm = x[:, :, sst_idx : sst_idx + 1]
    raw_sst = sst_proxy_norm * proxy_input_std[sst_idx].to(dtype=x.dtype, device=x.device) + proxy_input_mean[sst_idx].to(dtype=x.dtype, device=x.device)
    return (raw_sst - float(sst_mean)) / max(float(sst_std), 1e-6)


@torch.no_grad()
def predicted_future_proxy(
    proxy_model: FutureProxyPredictor,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    proxy_mean: torch.Tensor,
    proxy_std: torch.Tensor,
    pred_len: int,
    target_indices: Sequence[int],
    amp: bool = False,
) -> torch.Tensor:
    x = batch["x"].to(device, non_blocking=True)
    with torch.amp.autocast("cuda", enabled=amp):
        pred_norm = proxy_model(x)
    mean = proxy_mean[None, None, :, None, None].to(device=device, dtype=pred_norm.dtype)
    std = proxy_std[None, None, :, None, None].to(device=device, dtype=pred_norm.dtype)
    pred_raw = pred_norm * std + mean
    future = torch.zeros(
        (pred_raw.shape[0], pred_len, pred_raw.shape[2], pred_raw.shape[3], pred_raw.shape[4]),
        dtype=pred_raw.dtype,
        device=device,
    )
    for local_idx, lead_idx in enumerate(target_indices):
        future[:, lead_idx] = pred_raw[:, local_idx]
    return future


def evaluate_modes(
    *,
    sst_model: torch.nn.Module,
    proxy_model: FutureProxyPredictor,
    loader: DataLoader,
    device: torch.device,
    modes: Sequence[str],
    pred_len: int,
    target_indices: Sequence[int],
    proxy_mean: torch.Tensor,
    proxy_std: torch.Tensor,
    proxy_channel_names: Sequence[str],
    proxy_input_mean: torch.Tensor,
    proxy_input_std: torch.Tensor,
    sst_mean: float,
    sst_std: float,
    loss_params: dict,
    threshold: float,
    max_batches: Optional[int],
    amp: bool,
) -> Dict[str, Any]:
    sst_model.eval()
    proxy_model.eval()
    totals = {
        mode: {
            "loss": 0.0,
            "batches": 0.0,
            "overall": init_acc(),
            "by_event": {event_type: init_acc() for event_type in EVENT_TYPES},
            "by_lead_event": {(lead + 1, event_type): init_acc() for lead in range(pred_len) for event_type in EVENT_TYPES},
        }
        for mode in modes
    }
    for batch_idx, batch in enumerate(tqdm(loader, desc="evaluate predicted proxy SST")):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x_proxy = batch["x"].to(device, non_blocking=True)
        x_sst = sst_input_from_proxy_batch(
            x_proxy,
            proxy_channel_names,
            proxy_input_mean,
            proxy_input_std,
            sst_mean,
            sst_std,
        )
        y = batch["y"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        last_sst = batch["last_sst"].to(device, non_blocking=True)
        real_future = batch["future_forcing"].to(device, non_blocking=True)
        for mode in modes:
            if mode == "true_proxy":
                future = real_future
            elif mode == "predicted_proxy":
                future = predicted_future_proxy(proxy_model, batch, device, proxy_mean, proxy_std, pred_len, target_indices, amp=amp)
            elif mode == "zero_proxy":
                future = torch.zeros_like(real_future)
            else:
                raise ValueError(f"Unsupported mode {mode!r}; expected true_proxy, predicted_proxy, zero_proxy.")

            context = batch_context_with_future(batch, future, device)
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
            del future, context, out, pred, loss, pred_metric, y_metric, last_metric, err, true_tendency, pred_tendency, valid
        del x_proxy, x_sst, y, mask, last_sst, real_future

    results: Dict[str, Any] = {}
    for mode in modes:
        total_sse = totals[mode]["overall"]["sse"]
        results[mode] = {
            "loss": totals[mode]["loss"] / max(totals[mode]["batches"], 1.0),
            "overall": finalize_acc(totals[mode]["overall"]),
            "by_event": {
                event_type: finalize_acc(acc, total_sse)
                for event_type, acc in totals[mode]["by_event"].items()
            },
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
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="Override eval batch size. Use 1 on 16GB GPUs.")
    parser.add_argument("--amp", action="store_true", help="Use CUDA autocast during proxy/SST evaluation.")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["true_proxy", "predicted_proxy", "zero_proxy"],
        choices=["true_proxy", "predicted_proxy", "zero_proxy"],
    )
    args = parser.parse_args()

    out_dir = ensure_dir(args.output)
    device = default_device()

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
    target_leads = proxy_ckpt.get("target_leads", proxy_cfg.get("model", {}).get("future_proxy_predictor", {}).get("target_leads", [1, 2, 3, 4, 5]))
    target_indices = [int(lead) - 1 for lead in target_leads]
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

    sst_proxy_names = list(sst_cfg["data"].get("return_future_wind_proxy_channels", []))
    if list(proxy_names) != sst_proxy_names:
        raise ValueError(
            "Proxy predictor target channels must match SST oracle future proxy channels. "
            f"proxy={proxy_names}, sst={sst_proxy_names}"
        )

    dataset = NetCDFSequenceDataset(proxy_cfg["data"], args.split, proxy_channel_names, stats=proxy_input_stats)
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size or proxy_cfg["training"].get("batch_size", sst_cfg["training"].get("batch_size", 4))),
        shuffle=False,
        num_workers=int(proxy_cfg["data"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(proxy_cfg["data"].get("num_workers", 0)) > 0,
    )

    results = evaluate_modes(
        sst_model=sst_model,
        proxy_model=proxy_model,
        loader=loader,
        device=device,
        modes=args.modes,
        pred_len=int(sst_cfg["data"]["pred_len"]),
        target_indices=target_indices,
        proxy_mean=torch.as_tensor(proxy_stats.mean, dtype=torch.float32),
        proxy_std=torch.as_tensor(np.maximum(proxy_stats.std, 1e-6), dtype=torch.float32),
        proxy_channel_names=proxy_channel_names,
        proxy_input_mean=torch.as_tensor(proxy_input_stats.mean, dtype=torch.float32),
        proxy_input_std=torch.as_tensor(np.maximum(proxy_input_stats.std, 1e-6), dtype=torch.float32),
        sst_mean=float(sst_stats.mean[0]),
        sst_std=float(sst_stats.std[0]),
        loss_params=loss_kwargs(sst_cfg),
        threshold=float(args.threshold),
        max_batches=args.max_batches,
        amp=bool(args.amp and torch.cuda.is_available()),
    )

    payload = {
        "split": args.split,
        "threshold": float(args.threshold),
        "sst_config": args.sst_config,
        "sst_checkpoint": args.sst_checkpoint,
        "proxy_config": args.proxy_config,
        "proxy_checkpoint": args.proxy_checkpoint,
        "proxy_names": list(proxy_names),
        "target_leads": [int(lead) for lead in target_leads],
        "results": results,
    }
    with open(out_dir / "predicted_proxy_sst_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    summary_rows = []
    lead_rows = []
    for mode, metrics in results.items():
        overall = metrics["overall"]
        summary_rows.append({"mode": mode, "event_type": "overall", "loss": metrics["loss"], **overall})
        for event_type, vals in metrics["by_event"].items():
            summary_rows.append({"mode": mode, "event_type": event_type, "loss": metrics["loss"], **vals})
        for key, vals in metrics["by_lead_event"].items():
            lead, event_type = key.split("/", 1)
            lead_rows.append({"mode": mode, "lead_day": int(lead.replace("day", "")), "event_type": event_type, **vals})
    write_csv(out_dir / "summary_by_mode_event.csv", summary_rows)
    write_csv(out_dir / "lead_by_mode_event.csv", lead_rows)

    print()
    print("========== SST WITH PREDICTED FUTURE PROXY ==========")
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
            f"strong_amp={strong['amp_ratio']:.3f} strong_same={strong['same_sign_ratio']:.3f}"
        )
    print("=====================================================")


if __name__ == "__main__":
    main()

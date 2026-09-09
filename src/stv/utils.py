import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(path: str, **payload: Any) -> None:
    ensure_dir(os.path.dirname(path))
    torch.save(payload, path)


def attach_runtime_channel_stats(cfg: Dict[str, Any], channel_names: list, stats: Any) -> None:
    runtime = cfg.setdefault("_runtime", {})
    runtime["channel_names"] = list(channel_names)
    runtime["channel_stats_mean"] = np.asarray(stats.mean, dtype=np.float32).reshape(-1).tolist()
    runtime["channel_stats_std"] = np.asarray(stats.std, dtype=np.float32).reshape(-1).tolist()


def masked_mean(values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mask = mask.to(dtype=values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(eps)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mean((pred - target) ** 2, mask)


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mean((pred - target).abs(), mask)


@torch.no_grad()
def regression_metrics(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    mse = masked_mse(pred, target, mask)
    mae = masked_mae(pred, target, mask)
    return {
        "mse": float(mse.detach().cpu()),
        "rmse": float(torch.sqrt(mse).detach().cpu()),
        "mae": float(mae.detach().cpu()),
    }

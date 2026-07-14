from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
#生成可视化
# python scripts/test.py --config configs/stvformer_dynamics.yaml --checkpoint outputs/stvformer_dynamics/best.pt

def append_history_row(path: Path, row: Dict[str, float]) -> List[Dict[str, float]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_history(path)
    rows = [r for r in rows if int(r["epoch"]) != int(row["epoch"])]
    rows.append(row)
    rows.sort(key=lambda item: int(item["epoch"]))
    if rows:
        fieldnames = list(rows[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return rows


def read_history(path: Path) -> List[Dict[str, float]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return [
            {
                key: int(value) if key == "epoch" else float(value)
                for key, value in row.items()
            }
            for row in csv.DictReader(f)
        ]


def write_history_json(path: Path, rows: Iterable[Dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(rows), f, indent=2)


def plot_training_curves(history: List[Dict[str, float]], output_path: Path) -> None:
    if not history:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
    plots = [
        ("loss", "Loss", "train_loss", "val_loss"),
        ("mse", "MSE", "train_mse", "val_mse"),
        ("rmse", "RMSE (deg C)", "train_rmse_C", "val_rmse_C"),
        ("mae", "MAE (deg C)", "train_mae_C", "val_mae_C"),
    ]

    for ax, (_, title, train_key, val_key) in zip(axes.ravel(), plots):
        ax.plot(epochs, [row[train_key] for row in history], label="train", marker="o", linewidth=1.5)
        ax.plot(epochs, [row[val_key] for row in history], label="val", marker="o", linewidth=1.5)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_test_sample_maps(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    output_dir: Path,
    max_samples: int = 3,
    lead_indices: List[int] | None = None,
) -> None:
    """Save prediction/target/error maps.


    Args:
        pred: B, M, 1, H, W
        target: B, M, 1, H, W
        mask: B, M, 1, H, W
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    pred = np.asarray(pred)
    target = np.asarray(target)
    mask = np.asarray(mask)
    batch, pred_len = pred.shape[0], pred.shape[1]
    if lead_indices is None:
        lead_indices = sorted(set([0, pred_len // 2, pred_len - 1]))

    for sample_idx in range(min(batch, max_samples)):
        for lead_idx in lead_indices:
            valid = mask[sample_idx, lead_idx, 0] > 0
            y_true = np.ma.masked_where(~valid, target[sample_idx, lead_idx, 0])
            y_pred = np.ma.masked_where(~valid, pred[sample_idx, lead_idx, 0])
            error = np.ma.masked_where(~valid, pred[sample_idx, lead_idx, 0] - target[sample_idx, lead_idx, 0])

            vmin = float(min(y_true.min(), y_pred.min()))
            vmax = float(max(y_true.max(), y_pred.max()))
            err_abs = float(max(abs(error.min()), abs(error.max())))
            err_abs = max(err_abs, 1e-6)

            fig, axes = plt.subplots(1, 3, figsize=(13, 4), dpi=150)
            items = [
                (y_true, "Target SST (deg C)", "turbo", vmin, vmax),
                (y_pred, "Predicted SST (deg C)", "turbo", vmin, vmax),
                (error, "Prediction Error (deg C)", "coolwarm", -err_abs, err_abs),
            ]
            for ax, (data, title, cmap, lo, hi) in zip(axes, items):
                im = ax.imshow(data, cmap=cmap, vmin=lo, vmax=hi, origin="lower")
                ax.set_title(title)
                ax.set_xticks([])
                ax.set_yticks([])
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.suptitle(f"Sample {sample_idx}, lead day {lead_idx + 1}")
            fig.tight_layout()
            fig.savefig(output_dir / f"sample_{sample_idx:02d}_lead_{lead_idx + 1:02d}.png")
            plt.close(fig)


from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict

import torch


@dataclass(frozen=True)
class ScalarStats:
    mean: float
    std: float
    count: int

    def __post_init__(self) -> None:
        if self.std <= 0:
            raise ValueError(f"Normalization std must be positive, received {self.std}")
        if self.count < 1:
            raise ValueError(f"Normalization count must be positive, received {self.count}")


@dataclass(frozen=True)
class SSTNormalization:
    absolute_sst: ScalarStats
    delta_sst: ScalarStats

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "SSTNormalization":
        return cls(
            absolute_sst=ScalarStats(**payload["absolute_sst"]),
            delta_sst=ScalarStats(**payload["delta_sst"]),
        )

    @classmethod
    def load(cls, path: str | Path) -> "SSTNormalization":
        stats_path = Path(path).expanduser().resolve()
        if not stats_path.is_file():
            raise FileNotFoundError(
                f"Normalization file does not exist: {stats_path}. "
                "Run compute_normalization.py first."
            )
        with stats_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "absolute_sst": asdict(self.absolute_sst),
            "delta_sst": asdict(self.delta_sst),
        }

    @staticmethod
    def _normalize(values: torch.Tensor, stats: ScalarStats) -> torch.Tensor:
        return (values - float(stats.mean)) / float(stats.std)

    @staticmethod
    def _denormalize(values: torch.Tensor, stats: ScalarStats) -> torch.Tensor:
        return values * float(stats.std) + float(stats.mean)

    def normalize_absolute(self, values: torch.Tensor) -> torch.Tensor:
        return self._normalize(values, self.absolute_sst)

    def denormalize_absolute(self, values: torch.Tensor) -> torch.Tensor:
        return self._denormalize(values, self.absolute_sst)

    def normalize_delta(self, values: torch.Tensor) -> torch.Tensor:
        return self._normalize(values, self.delta_sst)

    def denormalize_delta(self, values: torch.Tensor) -> torch.Tensor:
        return self._denormalize(values, self.delta_sst)

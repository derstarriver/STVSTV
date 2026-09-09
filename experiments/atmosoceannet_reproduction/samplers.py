from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterator, List

import torch
from torch.utils.data import Sampler

from .dataset import OISSTSSTSequenceDataset


class YearGroupedShuffleSampler(Sampler[int]):
    """Shuffle years and samples within each year while preserving NetCDF locality."""

    def __init__(self, dataset: OISSTSSTSequenceDataset, seed: int) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0
        groups: Dict[int, List[int]] = defaultdict(list)
        for sample_index, start_position in enumerate(dataset.start_positions):
            year = int(dataset.catalog.dates[start_position].year)
            groups[year].append(sample_index)
        self.groups = dict(groups)
        self.years = sorted(self.groups)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        year_order = torch.randperm(len(self.years), generator=generator).tolist()
        for year_position in year_order:
            indices = self.groups[self.years[year_position]]
            order = torch.randperm(len(indices), generator=generator).tolist()
            for position in order:
                yield indices[position]

    def __len__(self) -> int:
        return len(self.dataset)

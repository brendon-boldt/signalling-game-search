# Copyright (c) Brendon Boldt, Facebook, Inc. and its affiliates.

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class Uniform(Dataset):
    def __init__(
        self, *, n_values: int, n_examples: int, n_distractors: int, n_attributes: int
    ) -> None:
        rng = np.random.default_rng()
        n_items = n_values**n_attributes
        assert n_distractors + 1 <= n_items
        choice_block_size = min(1000, n_items // (n_distractors + 1))

        choice = lambda: rng.choice(
            n_items, (choice_block_size, n_distractors + 1), replace=False
        )
        choices = np.concatenate(
            [choice() for _ in range(n_examples // choice_block_size + 1)]
        )
        choices = choices[:n_examples]
        labels = torch.tensor(rng.integers(n_distractors + 1, size=n_examples))
        na = np.newaxis
        candidatess = (
            choices[:, :, na]
            // (n_values ** np.arange(n_attributes)[na, na])
            % n_values
        )

        candidatess_ = torch.tensor(candidatess, dtype=torch.float)
        self.sender_obss = candidatess_[np.arange(len(candidatess_)), labels]
        self.labels = labels
        self.candidatess = candidatess_

    def get_n_features(self) -> Any:
        return self.sender_obss[0].size(0)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Any:
        return self.sender_obss[idx], self.labels[idx], self.candidatess[idx]


class RampJoint(Dataset):
    def __init__(
        self, *, n_values: int, n_examples: int, n_distractors: int, n_attributes: int
    ) -> None:
        # TODO Get global seed
        rng = np.random.default_rng()
        n_items = n_values**n_attributes
        assert n_distractors + 1 <= n_items
        choice_block_size = min(1000, n_items // (n_distractors + 1))

        weights = 1 + np.arange(n_items)
        p = weights / weights.sum()
        choice = lambda: rng.choice(
            n_items,
            (choice_block_size, n_distractors + 1),
            replace=False,
            p=p,
        )

        choices = np.concatenate(
            [choice() for _ in range(n_examples // choice_block_size + 1)]
        )
        choices = choices[:n_examples]
        labels = torch.tensor(rng.integers(n_distractors + 1, size=n_examples))
        na = np.newaxis
        candidatess = (
            choices[:, :, na]
            // (n_values ** np.arange(n_attributes)[na, na])
            % n_values
        )

        candidatess_ = torch.tensor(candidatess, dtype=torch.float)
        self.sender_obss = candidatess_[np.arange(len(candidatess_)), labels]
        self.labels = labels
        self.candidatess = candidatess_

    def get_n_features(self) -> Any:
        return self.sender_obss[0].size(0)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Any:
        return self.sender_obss[idx], self.labels[idx], self.candidatess[idx]

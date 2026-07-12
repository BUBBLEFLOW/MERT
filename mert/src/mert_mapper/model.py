from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class SpatialMappingMLP(nn.Module):
    """MVP mapping model: one continuous head and one preset head."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dims: Sequence[int],
        continuous_dim: int,
        preset_count: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        hidden_dims = tuple(int(value) for value in hidden_dims)
        if input_dim <= 0 or continuous_dim <= 0 or preset_count <= 0:
            raise ValueError("Model dimensions must be positive")
        if not hidden_dims or any(value <= 0 for value in hidden_dims):
            raise ValueError("hidden_dims must contain positive integers")

        layers: list[nn.Module] = []
        previous_dim = input_dim
        for index, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(previous_dim, hidden_dim))
            if index == 0:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            if index == 0 and dropout > 0:
                layers.append(nn.Dropout(dropout))
            previous_dim = hidden_dim

        self.backbone = nn.Sequential(*layers)
        self.continuous_head = nn.Linear(previous_dim, continuous_dim)
        self.preset_head = nn.Linear(previous_dim, preset_count)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(features)
        continuous = torch.sigmoid(self.continuous_head(hidden))
        preset_logits = self.preset_head(hidden)
        return continuous, preset_logits


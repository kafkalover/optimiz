"""Табличный ResNet для бинарной классификации событий MAGIC."""

from __future__ import annotations

import torch
from torch import nn


class ResBlock(nn.Module):
    """Остаточный блок с LayerNorm, GELU и dropout."""

    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class MagicTabularResNet(nn.Module):
    """ResNet над табличными признаками: проекция -> блоки -> заголовок."""

    def __init__(
        self,
        in_features: int = 10,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_features, hidden_dim)
        self.blocks = nn.Sequential(
            *[ResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.in_proj(x)))
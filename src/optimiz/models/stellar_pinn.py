"""PINN для безразмерной плотности звезды (уравнение Лейна — Эмдена, n = 1)."""

from __future__ import annotations

import torch
from torch import nn


class StellarPINN(nn.Module):
    """Сеть ``1 -> hidden -> hidden -> hidden -> 1`` с активацией Tanh.

    Инициализация Ксавье хорошо подходит для гладких Tanh-слоёв.
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        return self.net(xi)
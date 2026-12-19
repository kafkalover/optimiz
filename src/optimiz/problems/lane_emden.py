"""Уравнение Лейна — Эмдена при n = 1: физическая функция потерь и сетки.

Невязка ОДУ внутри звезды: ``xi * theta'' + 2 * theta' + xi * theta = 0``.
Граничные условия в центре (xi = 0): ``theta(0) = 1`` и ``theta'(0) = 0``.
Аналитическое решение: ``theta(xi) = sin(xi) / xi`` (предел 1.0 при xi -> 0).
"""

from __future__ import annotations

import math

import torch
from torch import nn


def lane_emden_collocation_grid(
    device: torch.device, n_points: int = 300, xi_min: float = 0.005, xi_max: float = math.pi
) -> torch.Tensor:
    """Сетка коллокационных точек по радиусу от центра до поверхности."""
    return torch.linspace(xi_min, xi_max, n_points, device=device).unsqueeze(1)


def lane_emden_eval_grid(device: torch.device, n_points: int = 500) -> torch.Tensor:
    """Сетка точек для оценки решения (включая центр xi = 0)."""
    return torch.linspace(0.0, math.pi, n_points, device=device).unsqueeze(1)


def lane_emden_exact(xi: torch.Tensor) -> torch.Tensor:
    """Аналитическое решение ``theta(xi) = sin(xi) / xi`` с пределом 1.0 в нуле."""
    theta = torch.ones_like(xi)
    mask = xi.abs() > 1e-12
    theta[mask] = torch.sin(xi[mask]) / xi[mask]
    return theta


def compute_physics_loss(
    model: nn.Module, xi_colloc: torch.Tensor, bc_weight: float = 10.0
) -> tuple[torch.Tensor, float, float]:
    """Возвращает ``(total_loss, loss_pde, loss_bc)``.

    Производные по радиусу берутся через autograd; точка xi = 0 создаётся
    на том же устройстве, что и коллокационная сетка.
    """
    xi = xi_colloc.clone().detach().requires_grad_(True)
    theta = model(xi)

    # Первая и вторая производные плотности по радиусу через autograd
    dtheta = torch.autograd.grad(theta.sum(), xi, create_graph=True)[0]
    d2theta = torch.autograd.grad(dtheta.sum(), xi, create_graph=True)[0]

    # Невязка ОДУ внутри звезды
    residual = xi * d2theta + 2.0 * dtheta + xi * theta
    loss_pde = torch.mean(residual**2)

    # Граничные условия в центре ядра (xi = 0)
    xi_core = torch.zeros((1, 1), device=xi_colloc.device, requires_grad=True)
    theta_core = model(xi_core)
    dtheta_core = torch.autograd.grad(theta_core.sum(), xi_core, create_graph=True)[0]
    loss_bc = (theta_core - 1.0) ** 2 + dtheta_core**2

    total_loss = loss_pde + bc_weight * loss_bc.squeeze()
    return total_loss, loss_pde.item(), loss_bc.item()
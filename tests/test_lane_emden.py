"""Тесты физической задачи Лейна — Эмдена."""

import torch

from optimiz.models import StellarPINN
from optimiz.problems.lane_emden import (
    compute_physics_loss,
    lane_emden_collocation_grid,
    lane_emden_eval_grid,
    lane_emden_exact,
)


def test_exact_solution_boundary_values():
    xi = lane_emden_eval_grid(torch.device("cpu"))
    theta = lane_emden_exact(xi)
    # В центре предел sin(xi)/xi -> 1
    assert torch.isclose(theta[0], torch.tensor(1.0))
    # На поверхности xi = pi: sin(pi)/pi = 0
    assert torch.isclose(theta[-1], torch.tensor(0.0), atol=1e-6)


def test_physics_loss_finite_and_nonnegative():
    torch.manual_seed(0)
    model = StellarPINN(hidden_dim=8)
    xi = lane_emden_collocation_grid(torch.device("cpu"), n_points=16)
    total, pde, bc = compute_physics_loss(model, xi)
    assert torch.isfinite(total)
    assert total.item() >= 0.0
    assert pde >= 0.0 and bc >= 0.0


def test_physics_loss_backward():
    torch.manual_seed(0)
    model = StellarPINN(hidden_dim=8)
    xi = lane_emden_collocation_grid(torch.device("cpu"), n_points=16)
    total, _, _ = compute_physics_loss(model, xi)
    total.backward()
    assert any(p.grad is not None for p in model.parameters())
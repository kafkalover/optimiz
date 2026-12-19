"""Тесты architectures моделей."""

import torch

from optimiz.models import MagicTabularResNet, StellarPINN


def test_stellar_pinn_forward_shape():
    model = StellarPINN(hidden_dim=8)
    x = torch.linspace(0.1, 3.0, 5).unsqueeze(1)
    y = model(x)
    assert y.shape == (5, 1)


def test_magic_resnet_forward_shape():
    model = MagicTabularResNet(in_features=10, hidden_dim=16, num_blocks=2)
    x = torch.randn(4, 10)
    y = model(x)
    assert y.shape == (4, 1)


def test_stellar_pinn_gradients_flow():
    model = StellarPINN(hidden_dim=8)
    x = torch.linspace(0.1, 3.0, 4).unsqueeze(1).requires_grad_(False)
    model(x).sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
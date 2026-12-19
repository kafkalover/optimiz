"""Тесты дифференцируемой космологической модели."""

import torch

from optimiz.problems.supernova import chi2_loss, distance_modulus_model


def test_distance_modulus_shape_and_finite():
    z = torch.linspace(0.01, 1.0, 8)
    mu = distance_modulus_model(
        z, torch.tensor(0.3), torch.tensor(0.7), torch.tensor(43.0)
    )
    assert mu.shape == z.shape
    assert torch.isfinite(mu).all()


def test_chi2_zero_at_true_parameters():
    z = torch.linspace(0.01, 1.0, 8)
    sigma = torch.full_like(z, 0.2)
    mu_obs = distance_modulus_model(
        z, torch.tensor(0.3), torch.tensor(0.7), torch.tensor(43.0)
    )
    loss = chi2_loss(
        z, mu_obs, sigma, torch.tensor(0.3), torch.tensor(0.7), torch.tensor(43.0)
    )
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-8)


def test_distance_modulus_gradients_through_curvature():
    # Проверяет градиенты вблизи плоского предела Omega_k = 0 (ветка Тейлора)
    z = torch.linspace(0.01, 1.0, 8)
    om = torch.tensor(0.3, requires_grad=True)
    ol = torch.tensor(0.7, requires_grad=True)
    m = torch.tensor(43.0, requires_grad=True)
    distance_modulus_model(z, om, ol, m).sum().backward()
    assert om.grad is not None and torch.isfinite(om.grad).all()
    assert ol.grad is not None and torch.isfinite(ol.grad).all()
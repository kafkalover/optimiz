"""Тест оптимизатора SOAP на квадратичной функции."""

import torch

from optimiz.optimizers import ReferenceSOAP


def test_soap_reduces_quadratic_loss():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(4, 3))
    opt = ReferenceSOAP([w], lr=0.1)

    def loss_fn():
        return (w**2).sum()

    first = loss_fn().item()
    for _ in range(30):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()

    assert loss_fn().item() < first


def test_soap_handles_bias_vectors():
    torch.manual_seed(0)
    mat = torch.nn.Parameter(torch.randn(3, 2))
    bias = torch.nn.Parameter(torch.zeros(3))
    opt = ReferenceSOAP([mat, bias], lr=0.1)

    for _ in range(10):
        opt.zero_grad()
        loss = (mat**2).sum() + (bias**2).sum()
        loss.backward()
        opt.step()

    assert torch.isfinite(mat).all() and torch.isfinite(bias).all()
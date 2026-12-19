"""Эталонная реализация SOAP-оптимизатора."""

from __future__ import annotations

import torch


class ReferenceSOAP(torch.optim.Optimizer):
    """
    Упрощенная эталонная реализация SOAP (Shampoo + Adam in Preconditioner's Eigenbasis).
    Для 2D-матриц весов вычисляет собственные векторы матриц корреляции градиентов L = G G^T
    и R = G^T G, поворачивает градиент в этот базис, делает шаг Adam и поворачивает обратно.
    """

    def __init__(
        self, params, lr=3e-3, betas=(0.95, 0.95), eps=1e-8, weight_decay=0.0, freq=10
    ):
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, freq=freq
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, eps, wd, freq = (
                group["lr"],
                group["eps"],
                group["weight_decay"],
                group["freq"],
            )

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    if p.ndim == 2:
                        m, n = p.shape
                        state["L"] = torch.eye(m, device=p.device, dtype=p.dtype) * eps
                        state["R"] = torch.eye(n, device=p.device, dtype=p.dtype) * eps
                        state["QL"] = torch.eye(m, device=p.device, dtype=p.dtype)
                        state["QR"] = torch.eye(n, device=p.device, dtype=p.dtype)

                state["step"] += 1
                t = state["step"]

                if p.ndim == 2:
                    # 1. Обновляем левую и правую матрицы кривизны Shampoo
                    state["L"].mul_(beta2).add_(grad @ grad.T, alpha=1.0 - beta2)
                    state["R"].mul_(beta2).add_(grad.T @ grad, alpha=1.0 - beta2)

                    # 2. Периодически обновляем собственный базис (поворот осей оврага)
                    if t == 1 or t % freq == 0:
                        _, state["QL"] = torch.linalg.eigh(state["L"])
                        _, state["QR"] = torch.linalg.eigh(state["R"])

                    QL, QR = state["QL"], state["QR"]
                    # 3. Проецируем градиент в повернутый базис и делаем адаптивный шаг Adam
                    g_rot = QL.T @ grad @ QR
                    state["exp_avg"].mul_(beta1).add_(g_rot, alpha=1.0 - beta1)
                    state["exp_avg_sq"].mul_(beta2).addcmul_(
                        g_rot, g_rot, value=1.0 - beta2
                    )

                    m_hat = state["exp_avg"] / (1.0 - beta1**t)
                    v_hat = state["exp_avg_sq"] / (1.0 - beta2**t)
                    step_rot = m_hat / (v_hat.sqrt() + eps)

                    # 4. Возвращаем обновление в исходные координаты весов
                    update = QL @ step_rot @ QR.T
                else:
                    # Для 1D-векторов смещения (bias) выполняется обычный шаг Adam
                    state["exp_avg"].mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    state["exp_avg_sq"].mul_(beta2).addcmul_(
                        grad, grad, value=1.0 - beta2
                    )
                    m_hat = state["exp_avg"] / (1.0 - beta1**t)
                    v_hat = state["exp_avg_sq"] / (1.0 - beta2**t)
                    update = m_hat / (v_hat.sqrt() + eps)

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss
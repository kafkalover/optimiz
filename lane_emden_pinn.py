import copy
import math
import time

import matplotlib.pyplot as plt
import torch
from torch import nn

# Используем float64: для PINN и линейного поиска Строгого Вольфе в L-BFGS
# двойная точность позволяет опуститься ниже порога float32 (~1e-7).
torch.set_default_dtype(torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Архитектура нейросети (PINN)
# ---------------------------------------------------------------------------
class StellarPINN(nn.Module):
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
        # Инициализация Ксавье хорошо подходит для гладких активаций Tanh
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        return self.net(xi)


# ---------------------------------------------------------------------------
# 2. Физическая функция потерь (Уравнение Лейна — Эмдена при n = 1)
# ---------------------------------------------------------------------------
def compute_physics_loss(
    model: nn.Module, xi_colloc: torch.Tensor, bc_weight: float = 10.0
):
    # Включаем отслеживание градиентов по входной координате радиуса xi
    xi = xi_colloc.clone().detach().requires_grad_(True)
    theta = model(xi)

    # Первая и вторая производные плотности по радиусу через autograd
    dtheta = torch.autograd.grad(theta.sum(), xi, create_graph=True)[0]
    d2theta = torch.autograd.grad(dtheta.sum(), xi, create_graph=True)[0]

    # Невязка ОДУ внутри звезды: xi * theta'' + 2 * theta' + xi * theta^1 = 0
    residual = xi * d2theta + 2.0 * dtheta + xi * theta
    loss_pde = torch.mean(residual**2)

    # Граничные условия в центре ядра (xi = 0): theta(0) = 1 и theta'(0) = 0
    xi_core = torch.zeros((1, 1), device=device, requires_grad=True)
    theta_core = model(xi_core)
    dtheta_core = torch.autograd.grad(theta_core.sum(), xi_core, create_graph=True)[0]
    loss_bc = (theta_core - 1.0) ** 2 + dtheta_core**2

    total_loss = loss_pde + bc_weight * loss_bc.squeeze()
    return total_loss, loss_pde.item(), loss_bc.item()


# ---------------------------------------------------------------------------
# 3. Оптимизатор SOAP (программная реализация предобуславливания в собственном базисе)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 4. Запуск эксперимента и сравнение трех стратегий
# ---------------------------------------------------------------------------
def run_benchmark():
    print(f"Устройство вычислений: {device} | Точность: {torch.get_default_dtype()}\n")
    torch.manual_seed(42)

    # Сетка точек по радиусу от центра (0.005) до теоретической поверхности звезды (pi)
    xi_train = torch.linspace(0.005, math.pi, 300, device=device).unsqueeze(1)
    xi_eval = torch.linspace(0.0, math.pi, 500, device=device).unsqueeze(1)

    # Точное аналитическое решение: theta(xi) = sin(xi) / xi (при xi=0 предел равен 1.0)
    theta_exact = torch.ones_like(xi_eval)
    theta_exact[1:] = torch.sin(xi_eval[1:]) / xi_eval[1:]

    # Общая стартовая инициализация весов для всех методов
    base_model = StellarPINN(hidden_dim=64).to(device)
    total_steps = 2000

    histories = {}
    predictions = {}
    summary_rows = []

    # --- Метод 1: Базовый AdamW ---
    model_adamw = copy.deepcopy(base_model)
    opt_adamw = torch.optim.AdamW(model_adamw.parameters(), lr=3e-3, weight_decay=0.0)
    loss_hist = []

    t0 = time.perf_counter()
    for _ in range(total_steps):
        opt_adamw.zero_grad()
        loss, _, _ = compute_physics_loss(model_adamw, xi_train)
        loss.backward()
        opt_adamw.step()
        loss_hist.append(loss.item())
    dt = time.perf_counter() - t0
    histories["AdamW"] = loss_hist
    predictions["AdamW"] = model_adamw
    summary_rows.append(("AdamW (2000 шагов)", model_adamw, loss_hist[-1], dt))

    # --- Метод 2: Гибрид AdamW (1200 шагов) -> L-BFGS (800 шагов, Strong Wolfe) ---
    model_hybrid = copy.deepcopy(base_model)
    opt_warm = torch.optim.AdamW(model_hybrid.parameters(), lr=3e-3, weight_decay=0.0)
    loss_hist = []

    t0 = time.perf_counter()
    for _ in range(1200):
        opt_warm.zero_grad()
        loss, _, _ = compute_physics_loss(model_hybrid, xi_train)
        loss.backward()
        opt_warm.step()
        loss_hist.append(loss.item())

    opt_lbfgs = torch.optim.LBFGS(
        model_hybrid.parameters(),
        lr=1.0,
        max_iter=1,  # 1 квазиньютоновский шаг на итерацию цикла для гладкой записи кривой
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    for _ in range(800):

        def closure():
            opt_lbfgs.zero_grad()
            loss_val, _, _ = compute_physics_loss(model_hybrid, xi_train)
            loss_val.backward()
            return loss_val

        loss = opt_lbfgs.step(closure)
        loss_hist.append(loss.item())
    dt = time.perf_counter() - t0
    histories["AdamW + L-BFGS"] = loss_hist
    predictions["AdamW + L-BFGS"] = model_hybrid
    summary_rows.append(("AdamW + L-BFGS", model_hybrid, loss_hist[-1], dt))

    # --- Метод 3: Передовой SOAP ---
    model_soap = copy.deepcopy(base_model)
    opt_soap = ReferenceSOAP(
        model_soap.parameters(), lr=3e-3, betas=(0.95, 0.95), freq=10
    )
    loss_hist = []

    t0 = time.perf_counter()
    for _ in range(total_steps):
        opt_soap.zero_grad()
        loss, _, _ = compute_physics_loss(model_soap, xi_train)
        loss.backward()
        opt_soap.step()
        loss_hist.append(loss.item())
    dt = time.perf_counter() - t0
    histories["SOAP"] = loss_hist
    predictions["SOAP"] = model_soap
    summary_rows.append(("SOAP (2000 шагов)", model_soap, loss_hist[-1], dt))

    # -----------------------------------------------------------------------
    # 5. Вывод физической таблицы результатов
    # -----------------------------------------------------------------------
    header = f"{'Метод':<22} | {'Physics Loss':<12} | {'RMSE vs sin(x)/x':<16} | {'Ядро theta(0)':<13} | {'Поверхн. theta(pi)':<18} | {'Время, с':<8}"
    print(header)
    print("-" * len(header))

    for name, model, final_loss, elapsed in summary_rows:
        with torch.no_grad():
            pred = model(xi_eval)
            rmse = torch.sqrt(torch.mean((pred - theta_exact) ** 2)).item()
            core_val = pred[0].item()
            surf_val = pred[-1].item()
        print(
            f"{name:<22} | {final_loss:<12.2e} | {rmse:<16.2e} | {core_val:<13.6f} | {surf_val:<+18.2e} | {elapsed:<8.2f}"
        )

    # -----------------------------------------------------------------------
    # 6. Отрисовка графиков для статьи
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    colors = {"AdamW": "#d95f02", "AdamW + L-BFGS": "#1b9e77", "SOAP": "#7570b3"}

    # Панель 1: Сходимость функции потерь (лог-шкала)
    ax = axes[0]
    for name, hist in histories.items():
        ax.plot(hist, label=name, color=colors[name], linewidth=1.8)
    ax.axvline(1200, color="gray", linestyle="--", alpha=0.6, label="Старт L-BFGS")
    ax.set_yscale("log")
    ax.set_title("Сходимость физической функции потерь")
    ax.set_xlabel("Итерация")
    ax.set_ylabel("Loss (log scale)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend()

    # Панель 2: Профиль плотности звезды от центра до поверхности
    ax = axes[1]
    xi_np = xi_eval.cpu().numpy().flatten()
    ax.plot(
        xi_np,
        theta_exact.cpu().numpy().flatten(),
        "k--",
        linewidth=2.2,
        label="Аналитика: sin(ξ)/ξ",
    )
    for name, model in predictions.items():
        with torch.no_grad():
            y_pred = model(xi_eval).cpu().numpy().flatten()
        ax.plot(
            xi_np, y_pred, color=colors[name], alpha=0.85, linewidth=1.5, label=name
        )
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    ax.set_title("Профиль плотности звезды θ(ξ)")
    ax.set_xlabel("Безразмерный радиус ξ")
    ax.set_ylabel("Безразмерная плотность θ")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()

    # Панель 3: Поточечная абсолютная ошибка по радиусу (лог-шкала)
    ax = axes[2]
    for name, model in predictions.items():
        with torch.no_grad():
            abs_err = torch.abs(model(xi_eval) - theta_exact).cpu().numpy().flatten()
        ax.plot(xi_np, abs_err + 1e-12, color=colors[name], linewidth=1.8, label=name)
    ax.set_yscale("log")
    ax.set_title("Абсолютная ошибка |θ_pred - θ_exact|")
    ax.set_xlabel("Безразмерный радиус ξ")
    ax.set_ylabel("Ошибка (log scale)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend()

    plt.tight_layout()
    plt.savefig("lane_emden_benchmark.png")
    print("\nГрафик сохранен в файл: lane_emden_benchmark.png")
    plt.show()


if __name__ == "__main__":
    run_benchmark()

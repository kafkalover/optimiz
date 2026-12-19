"""Бенчмарк PINN для уравнения Лейна — Эмдена.

Сравнение трёх стратегий оптимизации физической функции потерь:
базовый AdamW, гибрид AdamW -> L-BFGS (Strong Wolfe) и SOAP.
"""

from __future__ import annotations

import copy
import time

import matplotlib.pyplot as plt
import torch

from ..config import get_device, set_seed, use_double_precision
from ..models import StellarPINN
from ..optimizers import ReferenceSOAP
from ..plotting import save_figure, style_grid
from ..problems.lane_emden import (
    compute_physics_loss,
    lane_emden_collocation_grid,
    lane_emden_eval_grid,
    lane_emden_exact,
)
from ..reporting import print_table

# Палитра под методы бенчмарка (порядок совпадает с PLOT-панелями).
_COLORS = {
    "AdamW": "#d95f02",
    "AdamW + L-BFGS": "#1b9e77",
    "SOAP": "#7570b3",
}

_FIG_PATH = "figures/lane_emden_benchmark.png"


def run_benchmark(
    total_steps: int = 2000,
    warmup_steps: int = 1200,
    lbfgs_steps: int = 800,
    hidden_dim: int = 64,
    lr: float = 3e-3,
    show: bool = True,
) -> None:
    """Запускает сравнение AdamW / AdamW+L-BFGS / SOAP и строит графики."""
    use_double_precision()
    device = get_device()
    print(f"Устройство вычислений: {device} | Точность: {torch.get_default_dtype()}\n")
    set_seed(42)

    # Сетка точек по радиусу от центра (0.005) до поверхности звезды (pi)
    xi_train = lane_emden_collocation_grid(device)
    xi_eval = lane_emden_eval_grid(device)
    theta_exact = lane_emden_exact(xi_eval)

    # Общая стартовая инициализация весов для всех методов
    base_model = StellarPINN(hidden_dim=hidden_dim).to(device)

    histories: dict[str, list[float]] = {}
    predictions: dict[str, torch.nn.Module] = {}
    summary_rows: list[tuple[str, torch.nn.Module, float, float]] = []

    # --- Метод 1: Базовый AdamW ---
    model_adamw = copy.deepcopy(base_model)
    opt_adamw = torch.optim.AdamW(model_adamw.parameters(), lr=lr, weight_decay=0.0)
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
    summary_rows.append((f"AdamW ({total_steps} шагов)", model_adamw, loss_hist[-1], dt))

    # --- Метод 2: Гибрид AdamW (1200 шагов) -> L-BFGS (800 шагов, Strong Wolfe) ---
    model_hybrid = copy.deepcopy(base_model)
    opt_warm = torch.optim.AdamW(model_hybrid.parameters(), lr=lr, weight_decay=0.0)
    loss_hist = []

    t0 = time.perf_counter()
    for _ in range(warmup_steps):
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

    for _ in range(lbfgs_steps):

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
        model_soap.parameters(), lr=lr, betas=(0.95, 0.95), freq=10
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
    summary_rows.append((f"SOAP ({total_steps} шагов)", model_soap, loss_hist[-1], dt))

    # -----------------------------------------------------------------------
    # Вывод физической таблицы результатов
    # -----------------------------------------------------------------------
    rows = []
    for name, model, final_loss, elapsed in summary_rows:
        with torch.no_grad():
            pred = model(xi_eval)
            rmse = torch.sqrt(torch.mean((pred - theta_exact) ** 2)).item()
            core_val = pred[0].item()
            surf_val = pred[-1].item()
        rows.append(
            [
                name,
                f"{final_loss:.2e}",
                f"{rmse:.2e}",
                f"{core_val:.6f}",
                f"{surf_val:+.2e}",
                f"{elapsed:.2f}",
            ]
        )
    print_table(
        ["Метод", "Physics Loss", "RMSE vs sin(x)/x", "Ядро theta(0)", "Поверхн. theta(pi)", "Время, с"],
        rows,
    )

    _plot(histories, predictions, xi_eval, theta_exact, warmup_steps=warmup_steps, show=show)


def _plot(histories, predictions, xi_eval, theta_exact, *, warmup_steps: int, show: bool) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

    # Панель 1: Сходимость функции потерь (лог-шкала)
    ax = axes[0]
    for name, hist in histories.items():
        ax.plot(hist, label=name, color=_COLORS[name], linewidth=1.8)
    ax.axvline(warmup_steps, color="gray", linestyle="--", alpha=0.6, label="Старт L-BFGS")
    ax.set_yscale("log")
    ax.set_title("Сходимость физической функции потерь")
    ax.set_xlabel("Итерация")
    ax.set_ylabel("Loss (log scale)")
    style_grid(ax, which="both")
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
            xi_np, y_pred, color=_COLORS[name], alpha=0.85, linewidth=1.5, label=name
        )
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    ax.set_title("Профиль плотности звезды θ(ξ)")
    ax.set_xlabel("Безразмерный радиус ξ")
    ax.set_ylabel("Безразмерная плотность θ")
    style_grid(ax)
    ax.legend()

    # Панель 3: Поточечная абсолютная ошибка по радиусу (лог-шкала)
    ax = axes[2]
    for name, model in predictions.items():
        with torch.no_grad():
            abs_err = torch.abs(model(xi_eval) - theta_exact).cpu().numpy().flatten()
        ax.plot(xi_np, abs_err + 1e-12, color=_COLORS[name], linewidth=1.8, label=name)
    ax.set_yscale("log")
    ax.set_title("Абсолютная ошибка |θ_pred - θ_exact|")
    ax.set_xlabel("Безразмерный радиус ξ")
    ax.set_ylabel("Ошибка (log scale)")
    style_grid(ax, which="both")
    ax.legend()

    save_figure(fig, _FIG_PATH, show=show)


if __name__ == "__main__":
    run_benchmark()
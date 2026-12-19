"""Бенчмарк космологии сверхновых: AdamW, L-BFGS и Augmented Lagrangian (KKT).

Ограничение плоской Вселенной ``Omega_m + Omega_Lambda = 1`` выполняется
методом расширенной функции Лагранжа; проверяется условие стационарности KKT.
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from ..config import get_device, use_double_precision
from ..plotting import save_figure, style_grid
from ..problems.supernova import chi2_loss, distance_modulus_model, load_supernova_data
from ..reporting import print_table

_FIG_PATH = "figures/supernova_lagrange_benchmark.png"


def run_benchmark(show: bool = True) -> None:
    """Сравнивает безусловные и условные методы и строит графики."""
    use_double_precision()
    z, mu_obs, sigma = load_supernova_data()
    n_sne = len(z)
    dof = n_sne - 3

    # Стартовая точка для всех методов: мир с высокой плотностью материи (вдали от оптимума)
    init_vals = (0.85, 0.15, 43.0)

    # --- Метод 1: Безусловный AdamW (400 шагов) ---
    om_adam = torch.tensor(init_vals[0], requires_grad=True)
    ol_adam = torch.tensor(init_vals[1], requires_grad=True)
    m_adam = torch.tensor(init_vals[2], requires_grad=True)

    opt_adam = torch.optim.AdamW(
        [om_adam, ol_adam, m_adam], lr=1.5e-2, weight_decay=0.0
    )
    sched_adam = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_adam, T_max=400, eta_min=1e-4
    )
    traj_adam = [(om_adam.item(), ol_adam.item())]

    t0 = time.perf_counter()
    for _ in range(400):
        opt_adam.zero_grad()
        loss = chi2_loss(z, mu_obs, sigma, om_adam, ol_adam, m_adam)
        loss.backward()
        opt_adam.step()
        sched_adam.step()
        traj_adam.append((om_adam.item(), ol_adam.item()))
    t_adam = time.perf_counter() - t0
    loss_adam = chi2_loss(z, mu_obs, sigma, om_adam, ol_adam, m_adam).item()

    # --- Метод 2: Безусловный квазиньютоновский L-BFGS (Strong Wolfe) ---
    om_lbfgs = torch.tensor(init_vals[0], requires_grad=True)
    ol_lbfgs = torch.tensor(init_vals[1], requires_grad=True)
    m_lbfgs = torch.tensor(init_vals[2], requires_grad=True)

    opt_lbfgs = torch.optim.LBFGS(
        [om_lbfgs, ol_lbfgs, m_lbfgs],
        lr=1.0,
        max_iter=1,
        history_size=20,
        tolerance_grad=1e-12,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )
    traj_lbfgs = [(om_lbfgs.item(), ol_lbfgs.item())]

    t0 = time.perf_counter()
    for _ in range(45):

        def closure():
            opt_lbfgs.zero_grad()
            l_val = chi2_loss(z, mu_obs, sigma, om_lbfgs, ol_lbfgs, m_lbfgs)
            l_val.backward()
            return l_val

        opt_lbfgs.step(closure)
        traj_lbfgs.append((om_lbfgs.item(), ol_lbfgs.item()))
    t_lbfgs = time.perf_counter() - t0
    loss_lbfgs = chi2_loss(z, mu_obs, sigma, om_lbfgs, ol_lbfgs, m_lbfgs).item()

    # --- Метод 3: Условная оптимизация — Augmented Lagrangian + L-BFGS ---
    # Ограничение плоской Вселенной: h(Omega) = Omega_m + Omega_Lambda - 1 = 0
    om_al = torch.tensor(init_vals[0], requires_grad=True)
    ol_al = torch.tensor(init_vals[1], requires_grad=True)
    m_al = torch.tensor(init_vals[2], requires_grad=True)

    lam = 0.0  # Множитель Лагранжа
    rho = 20.0  # Штрафной коэффициент
    al_lam_hist = [lam]
    al_viol_hist = [abs(om_al.item() + ol_al.item() - 1.0)]
    traj_al = [(om_al.item(), ol_al.item())]

    t0 = time.perf_counter()
    for _ in range(10):
        inner_opt = torch.optim.LBFGS(
            [om_al, ol_al, m_al],
            lr=1.0,
            max_iter=30,
            history_size=20,
            tolerance_grad=1e-13,
            tolerance_change=1e-13,
            line_search_fn="strong_wolfe",
        )

        def aug_closure():
            inner_opt.zero_grad()
            base_l = chi2_loss(z, mu_obs, sigma, om_al, ol_al, m_al)
            h_val = om_al + ol_al - 1.0
            aug_l = base_l + lam * h_val + 0.5 * rho * (h_val**2)
            aug_l.backward()
            return aug_l

        inner_opt.step(aug_closure)

        # Двойственный шаг (обновление множителя Лагранжа)
        with torch.no_grad():
            h_curr = (om_al + ol_al - 1.0).item()
            lam = lam + rho * h_curr
            rho = min(rho * 2.0, 1e5)

        al_lam_hist.append(lam)
        al_viol_hist.append(abs(h_curr))
        traj_al.append((om_al.item(), ol_al.item()))
    t_al = time.perf_counter() - t0
    loss_al = chi2_loss(z, mu_obs, sigma, om_al, ol_al, m_al).item()

    # -----------------------------------------------------------------------
    # Проверка условий стационарности KKT и вывод сводной таблицы
    # -----------------------------------------------------------------------
    if om_al.grad is not None:
        om_al.grad.zero_()
    if ol_al.grad is not None:
        ol_al.grad.zero_()
    if m_al.grad is not None:
        m_al.grad.zero_()

    pure_loss_at_kkt = chi2_loss(z, mu_obs, sigma, om_al, ol_al, m_al)
    pure_loss_at_kkt.backward()
    grad_L = np.array([om_al.grad.item(), ol_al.grad.item()])
    grad_h = np.array([1.0, 1.0])
    kkt_residual = np.linalg.norm(grad_L + lam * grad_h)

    rows = [
        [
            "AdamW (безусловный)",
            f"{om_adam.item():.4f}",
            f"{ol_adam.item():.4f}",
            f"{1.0 - om_adam.item() - ol_adam.item():+.5f}",
            f"{2 * loss_adam / dof:.4f}",
            "—",
            f"{t_adam:.3f}",
        ],
        [
            "L-BFGS (безусловный)",
            f"{om_lbfgs.item():.4f}",
            f"{ol_lbfgs.item():.4f}",
            f"{1.0 - om_lbfgs.item() - ol_lbfgs.item():+.5f}",
            f"{2 * loss_lbfgs / dof:.4f}",
            "—",
            f"{t_lbfgs:.3f}",
        ],
        [
            "Aug. Lagrangian (плоский мир)",
            f"{om_al.item():.4f}",
            f"{ol_al.item():.4f}",
            f"{1.0 - om_al.item() - ol_al.item():+.5f}",
            f"{2 * loss_al / dof:.4f}",
            f"{lam:+.4f}",
            f"{t_al:.3f}",
        ],
    ]
    print_table(
        [
            "Метод оптимизации",
            "Omega_m",
            "Omega_L",
            "Omega_k",
            "chi2/dof",
            "Множитель lambda*",
            "Время, с",
        ],
        rows,
    )

    print("\nПроверка условия стационарности KKT в точке плоского мира:")
    print(
        f"  Градиент функции потерь grad L(Omega*) = [{grad_L[0]:+.5f}, {grad_L[1]:+.5f}]"
    )
    print(f"  Вектор -lambda* grad h(Omega*)        = [{-lam:+.5f}, {-lam:+.5f}]")
    print(f"  Норма невязки ||grad L + lambda* grad h|| = {kkt_residual:.2e}")

    _plot(
        z,
        mu_obs,
        sigma,
        traj_adam,
        traj_lbfgs,
        om_lbfgs,
        ol_lbfgs,
        m_lbfgs,
        om_al,
        ol_al,
        m_al,
        al_lam_hist,
        al_viol_hist,
        lam,
        grad_L,
        show=show,
    )


def _plot(
    z, mu_obs, sigma, traj_adam, traj_lbfgs,
    om_lbfgs, ol_lbfgs, m_lbfgs,
    om_al, ol_al, m_al,
    al_lam_hist, al_viol_hist, lam, grad_L,
    *, show: bool,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=150)

    # --- Панель 1: Контурный ландшафт оврага (Omega_m, Omega_Lambda) и векторы KKT ---
    ax = axes[0]
    om_grid = np.linspace(0.0, 1.05, 65)
    ol_grid = np.linspace(0.0, 1.25, 65)
    OM, OL = np.meshgrid(om_grid, ol_grid)
    CHI2_SURF = np.zeros_like(OM)

    m_fixed = torch.tensor(m_lbfgs.item())
    with torch.no_grad():
        for i in range(OM.shape[0]):
            for j in range(OM.shape[1]):
                val = chi2_loss(
                    z,
                    mu_obs,
                    sigma,
                    torch.tensor(OM[i, j]),
                    torch.tensor(OL[i, j]),
                    m_fixed,
                ).item()
                CHI2_SURF[i, j] = 2.0 * val

    delta_chi2 = CHI2_SURF - np.min(CHI2_SURF)
    levels = [1.0, 2.3, 6.18, 11.83, 25.0, 60.0, 150.0, 350.0]
    cs = ax.contour(OM, OL, delta_chi2, levels=levels, cmap="viridis", alpha=0.85)
    ax.clabel(cs, inline=True, fontsize=7, fmt="Δχ²=%.1f")

    # Прямая плоской Вселенной Omega_m + Omega_Lambda = 1
    x_line = np.linspace(0.0, 1.05, 100)
    ax.plot(
        x_line, 1.0 - x_line, "k--", linewidth=1.6, label="Плоский мир (Ωm + ΩΛ = 1)"
    )
    ax.text(0.68, 0.42, "Замкнутая\n(Ωk < 0)", fontsize=8, color="#444444")
    ax.text(0.12, 0.25, "Открытая\n(Ωk > 0)", fontsize=8, color="#444444")

    # Траектории спуска
    t_ad = np.array(traj_adam)
    t_lb = np.array(traj_lbfgs)
    ax.plot(
        t_ad[:, 0],
        t_ad[:, 1],
        "-",
        color="#d95f02",
        linewidth=1.6,
        label="AdamW (400 шагов)",
    )
    ax.plot(
        t_lb[:, 0],
        t_lb[:, 1],
        "o-",
        color="#1b9e77",
        markersize=3,
        linewidth=1.5,
        label="L-BFGS (безусл.)",
    )

    # Точки минимумов и вектор градиента KKT
    ax.scatter(
        om_lbfgs.item(),
        ol_lbfgs.item(),
        color="#1b9e77",
        edgecolor="black",
        s=65,
        zorder=6,
    )
    ax.scatter(
        om_al.item(),
        ol_al.item(),
        color="#7570b3",
        edgecolor="black",
        marker="D",
        s=65,
        zorder=7,
        label="KKT оптимум (плоский)",
    )

    # Нормированный вектор grad L в точке KKT (показывает перпендикуляр к прямой)
    g_norm = grad_L / (np.linalg.norm(grad_L) + 1e-12) * 0.16
    ax.arrow(
        om_al.item(),
        ol_al.item(),
        g_norm[0],
        g_norm[1],
        head_width=0.03,
        color="#7570b3",
        zorder=8,
    )

    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.0, 1.25)
    ax.set_title("Овраг вырождения (Ωm, ΩΛ) и KKT")
    ax.set_xlabel("Плотность материи Ωm")
    ax.set_ylabel("Плотность тёмной энергии ΩΛ")
    style_grid(ax, alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.5)

    # --- Панель 2: Диаграмма Хаббла (сверхновые Ia vs космологические модели) ---
    ax = axes[1]
    z_np = z.numpy()
    mu_np = mu_obs.numpy()
    sig_np = sigma.numpy()

    ax.errorbar(
        z_np,
        mu_np,
        yerr=sig_np,
        fmt=".",
        color="#888888",
        alpha=0.35,
        markersize=3,
        label="Сверхновые Ia (данные)",
    )

    z_smooth = torch.linspace(z_np.min(), z_np.max(), 200)
    with torch.no_grad():
        mu_flat = distance_modulus_model(z_smooth, om_al, ol_al, m_al).numpy()
        mu_open = distance_modulus_model(
            z_smooth, torch.tensor(0.3), torch.tensor(0.0), m_al
        ).numpy()
        mu_eds = distance_modulus_model(
            z_smooth, torch.tensor(1.0), torch.tensor(0.0), m_al
        ).numpy()

    zs = z_smooth.numpy()
    ax.plot(
        zs,
        mu_flat,
        color="#7570b3",
        linewidth=2.2,
        label=f"Плоский ΛCDM (Ωm={om_al.item():.2f}, ΩΛ={ol_al.item():.2f})",
    )
    ax.plot(
        zs,
        mu_open,
        "--",
        color="#d95f02",
        linewidth=1.6,
        label="Открытый без Λ (Ωm=0.3, ΩΛ=0)",
    )
    ax.plot(
        zs,
        mu_eds,
        ":",
        color="#1b9e77",
        linewidth=1.8,
        label="Эйнштейна–де Ситтера (Ωm=1, ΩΛ=0)",
    )

    ax.set_xscale("log")
    ax.set_title("Диаграмма Хаббла: ускорение Вселенной")
    ax.set_xlabel("Красное смещение z (log scale)")
    ax.set_ylabel("Модуль расстояния μ(z)")
    style_grid(ax, which="both", alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.5)

    # --- Панель 3: Сходимость множителя Лагранжа и невязки ограничения ---
    ax = axes[2]
    iters = np.arange(len(al_lam_hist))
    color_l = "#7570b3"
    color_v = "#d95f02"

    l1 = ax.plot(
        iters,
        al_lam_hist,
        "o-",
        color=color_l,
        linewidth=2.0,
        label="Множитель Лагранжа λ_k",
    )
    ax.axhline(lam, color=color_l, linestyle="--", alpha=0.5)
    ax.set_xlabel("Внешняя итерация Augmented Lagrangian")
    ax.set_ylabel("Значение множителя λ", color=color_l)
    ax.tick_params(axis="y", labelcolor=color_l)
    style_grid(ax, alpha=0.4)

    ax2 = ax.twinx()
    viol_safe = np.maximum(al_viol_hist, 1e-16)
    l2 = ax2.plot(
        iters,
        viol_safe,
        "s--",
        color=color_v,
        linewidth=1.8,
        label="|Ωm + ΩΛ - 1| (log)",
    )
    ax2.set_yscale("log")
    ax2.set_ylabel("Невязка ограничения |h(Ω)|", color=color_v)
    ax2.tick_params(axis="y", labelcolor=color_v)

    lines_all = l1 + l2
    labels_all = [l.get_label() for l in lines_all]
    ax.legend(lines_all, labels_all, loc="center right", fontsize=8)
    ax.set_title("Двойственный подъём λ_k и точность KKT")

    save_figure(fig, _FIG_PATH, show=show)


if __name__ == "__main__":
    run_benchmark()
"""Космология сверхновых типа Ia: каталог Union 2.1 и дифференцируемая
модель Фридмана (модуль расстояния mu(z) через численный интеграл)."""

from __future__ import annotations

import urllib.request

import numpy as np
import torch

UNION21_URL = "https://supernova.lbl.gov/Union/figures/SCPUnion2.1_mu_vs_z.txt"


def load_supernova_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Загружает каталог SCP Union 2.1 (580 сверхновых Ia).

    При недоступности сети строит синтетический аналог, повторяющий
    статистику и шум каталога. Возвращает ``(z, mu_obs, sigma)``.
    """
    try:
        req = urllib.request.Request(UNION21_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            lines = resp.read().decode("utf-8").splitlines()

        z_list, mu_list, err_list = [], [], []
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            z_list.append(float(parts[1]))
            mu_list.append(float(parts[2]))
            err_list.append(float(parts[3]))

        z = np.array(z_list, dtype=np.float64)
        mu = np.array(mu_list, dtype=np.float64)
        sigma = np.array(err_list, dtype=np.float64)
        source_name = f"Каталог SCP Union 2.1 ({len(z)} сверхновых Ia)"
    except Exception:
        # Резервный набор, повторяющий статистику и шум каталога Union 2.1
        rng = np.random.default_rng(42)
        z = np.sort(
            np.concatenate(
                [rng.uniform(0.015, 0.15, 180), rng.uniform(0.15, 1.41, 400)]
            )
        )
        sigma = rng.uniform(0.10, 0.35, size=len(z))
        # Истинная модель с лёгким смещением от плоского мира для демонстрации lambda*
        om_true, ol_true, m_true = 0.278, 0.725, 43.16
        ok_true = 1.0 - om_true - ol_true
        s_grid = np.linspace(0.0, 1.0, 500)[None, :]
        zp = z[:, None] * s_grid
        ez = np.sqrt(om_true * (1 + zp) ** 3 + ok_true * (1 + zp) ** 2 + ol_true)
        chi = np.trapezoid(1.0 / ez, s_grid, axis=1) * z
        mu_clean = 5.0 * np.log10((1.0 + z) * chi) + m_true
        mu = mu_clean + rng.normal(0.0, sigma)
        source_name = f"Синтетический аналог Union 2.1 ({len(z)} сверхновых Ia)"

    print(
        f"Источник данных: {source_name} | Диапазон z: [{z.min():.3f}, {z.max():.3f}]\n"
    )
    return (
        torch.from_numpy(z),
        torch.from_numpy(mu),
        torch.from_numpy(sigma),
    )


def distance_modulus_model(
    z: torch.Tensor,
    omega_m: torch.Tensor,
    omega_l: torch.Tensor,
    script_m: torch.Tensor,
    n_grid: int = 400,
) -> torch.Tensor:
    """
    Вычисляет теоретический модуль расстояния mu(z) через дифференцируемый
    численный интеграл torch.trapezoid с гладким переходом через плоский предел Omega_k = 0.
    """
    omega_k = 1.0 - omega_m - omega_l

    # Сетка интегрирования z' = z * s, s in [0, 1] (dtype устройства z)
    s_grid = torch.linspace(0.0, 1.0, n_grid, device=z.device, dtype=z.dtype)
    z_prime = z.unsqueeze(1) * s_grid.unsqueeze(0)
    one_plus_zp = 1.0 + z_prime

    e_sq = omega_m * (one_plus_zp**3) + omega_k * (one_plus_zp**2) + omega_l
    e_z = torch.sqrt(torch.clamp(e_sq, min=1e-10))

    # Сопутствующее расстояние chi(z) = int_0^z dz' / E(z')
    chi = torch.trapezoid(1.0 / e_z, s_grid, dim=1) * z

    # Геометрический множитель кривизны S_k(chi):
    # Вблизи Omega_k = 0 используем ряд Тейлора, чтобы избежать 0/0 в градиентах autograd
    u = omega_k * (chi**2)
    taylor_factor = 1.0 + u / 6.0 + (u**2) / 120.0 + (u**3) / 5040.0

    abs_ok = torch.abs(omega_k)
    safe_sqrt_ok = torch.sqrt(torch.clamp(abs_ok, min=1e-12))
    arg = safe_sqrt_ok * chi
    exact_factor = torch.where(
        omega_k > 0.0,
        torch.sinh(arg) / arg,
        torch.sin(arg) / arg,
    )
    curvature_factor = torch.where(torch.abs(u) < 1e-4, taylor_factor, exact_factor)

    d_l_dimless = (1.0 + z) * chi * curvature_factor
    return 5.0 * torch.log10(torch.clamp(d_l_dimless, min=1e-12)) + script_m


def chi2_loss(
    z: torch.Tensor,
    mu_obs: torch.Tensor,
    sigma: torch.Tensor,
    omega_m: torch.Tensor,
    omega_l: torch.Tensor,
    script_m: torch.Tensor,
) -> torch.Tensor:
    """ chi2-функция потерь: 0.5 * sum(((mu_pred - mu_obs) / sigma)**2). """
    mu_pred = distance_modulus_model(z, omega_m, omega_l, script_m)
    return 0.5 * torch.sum(((mu_pred - mu_obs) / sigma) ** 2)
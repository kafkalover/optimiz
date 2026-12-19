"""Общая конфигурация окружения вычислений (устройство, точность, seed)."""

from __future__ import annotations

import numpy as np
import torch


def get_device() -> torch.device:
    """Возвращает устройство вычислений: CUDA, если доступно, иначе CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def use_double_precision() -> None:
    """Устанавливает ``float64`` как dtype по умолчанию.

    Требуется для PINN и линейного поиска Строгого Вольфе в L-BFGS:
    двойная точность позволяет опуститься ниже порога float32 (~1e-7).
    """
    torch.set_default_dtype(torch.float64)


def set_seed(seed: int = 42) -> None:
    """Фиксирует случайность torch и numpy для воспроизводимости."""
    torch.manual_seed(seed)
    np.random.seed(seed)
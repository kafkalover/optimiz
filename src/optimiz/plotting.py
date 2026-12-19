"""Общие помощники для отрисовки графиков бенчмарков."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

# Единая палитра методов (совпадает с исходными скриптами).
PALETTE = ("#d95f02", "#1b9e77", "#7570b3")


def style_grid(ax, *, which: str = "major", alpha: float = 0.5) -> None:
    """Единственный сетчатый стиль для всех панелей."""
    ax.grid(True, which=which, linestyle=":", alpha=alpha)


def save_figure(fig, path: str | Path, *, show: bool = True) -> None:
    """Сохраняет фигуру (dpi=150), опционально показывает и закрывает её."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"\nГрафик сохранён в файл: {path}")
    if show:
        plt.show()
    plt.close(fig)
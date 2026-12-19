"""Бенчмарк классификации событий MAGIC (гамма/адрон).

Сравнение AdamW + Cosine, Schedule-Free AdamW и Muon + AdamW на табличном ResNet.
"""

from __future__ import annotations

import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from schedulefree import AdamWScheduleFree
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader

from ..config import get_device, set_seed
from ..models import MagicTabularResNet
from ..plotting import save_figure, style_grid
from ..problems.magic_muon import load_magic_data
from ..reporting import print_table

_COLORS = {
    "AdamW + Cosine": "#d95f02",
    "Schedule-Free AdamW": "#1b9e77",
    "Muon + AdamW": "#7570b3",
}

_FIG_PATH = "figures/magic_muon_benchmark.png"


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    optimizers: list,
    X_tensor: torch.Tensor,
    y_np: np.ndarray,
) -> dict:
    """Оценка метрик на сплите с учётом режима eval() в ScheduleFree."""
    model.eval()
    for opt in optimizers:
        if hasattr(opt, "eval"):
            opt.eval()

    probs = torch.sigmoid(model(X_tensor).squeeze(1)).cpu().numpy()
    # Копируем веса именно в режиме eval(), чтобы зафиксировать усреднённую траекторию ScheduleFree
    eval_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for opt in optimizers:
        if hasattr(opt, "train"):
            opt.train()

    roc_auc = roc_auc_score(y_np, probs)
    pr_auc = average_precision_score(y_np, probs)

    fpr, tpr, _ = roc_curve(y_np, probs)
    idx_80 = min(np.searchsorted(tpr, 0.80), len(tpr) - 1)
    hadron_rejection = (1.0 - fpr[idx_80]) * 100.0
    quality_factor = tpr[idx_80] / np.sqrt(max(fpr[idx_80], 1e-8))

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "hadron_rej": hadron_rejection,
        "q_factor": quality_factor,
        "fpr": fpr,
        "tpr": tpr,
        "weights": eval_weights,
    }


def train_experiment(
    name: str,
    base_model: nn.Module,
    train_loader: DataLoader,
    X_val: torch.Tensor,
    y_val: np.ndarray,
    X_test: torch.Tensor,
    y_test: np.ndarray,
    epochs: int = 60,
    device: torch.device | None = None,
) -> dict:
    """Цикл обучения одного метода; возвращает метрики на тесте (best ckpt)."""
    if device is None:
        device = get_device()
    model = copy.deepcopy(base_model).to(device)
    criterion = nn.BCEWithLogitsLoss()
    wd = 1e-2

    if name == "AdamW + Cosine":
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs, eta_min=1e-5
        )
        optimizers, schedulers = [opt], [sched]

    elif name == "Schedule-Free AdamW":
        opt = AdamWScheduleFree(
            model.parameters(), lr=2e-3, warmup_steps=100, weight_decay=wd
        )
        optimizers, schedulers = [opt], []

    elif name == "Muon + AdamW":
        muon_params = [p for p in model.blocks.parameters() if p.ndim == 2]
        muon_ids = {id(p) for p in muon_params}
        adamw_params = [p for p in model.parameters() if id(p) not in muon_ids]

        opt_muon = torch.optim.Muon(
            muon_params, lr=2e-3, momentum=0.95, weight_decay=wd
        )
        opt_adamw = torch.optim.AdamW(adamw_params, lr=2e-3, weight_decay=wd)

        sched_muon = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_muon, T_max=epochs, eta_min=1e-5
        )
        sched_adamw = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_adamw, T_max=epochs, eta_min=1e-5
        )

        optimizers = [opt_muon, opt_adamw]
        schedulers = [sched_muon, sched_adamw]
    else:
        raise ValueError(f"Неизвестный метод: {name}")

    for opt in optimizers:
        if hasattr(opt, "train"):
            opt.train()

    train_loss_hist = []
    val_auc_hist = []
    best_val_auc = -1.0
    best_epoch = 0
    best_weights = None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        total_samples = 0

        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            for opt in optimizers:
                opt.zero_grad()

            loss = criterion(model(bx), by)
            loss.backward()

            for opt in optimizers:
                opt.step()

            epoch_loss += loss.item() * bx.size(0)
            total_samples += bx.size(0)

        for sched in schedulers:
            sched.step()

        train_loss_hist.append(epoch_loss / total_samples)
        val_metrics = evaluate_split(model, optimizers, X_val, y_val)
        val_auc_hist.append(val_metrics["roc_auc"])

        if val_metrics["roc_auc"] > best_val_auc:
            best_val_auc = val_metrics["roc_auc"]
            best_epoch = epoch
            best_weights = val_metrics["weights"]

    elapsed = time.perf_counter() - t0

    # Загружаем лучший чекпойнт и оцениваем на независимой тестовой выборке
    best_model = copy.deepcopy(base_model).to(device)
    best_model.load_state_dict(best_weights)
    test_metrics = evaluate_split(best_model, [], X_test, y_test)

    test_metrics["train_loss_hist"] = train_loss_hist
    test_metrics["val_auc_hist"] = val_auc_hist
    test_metrics["best_val_auc"] = best_val_auc
    test_metrics["best_epoch"] = best_epoch
    test_metrics["time"] = elapsed
    return test_metrics


def run_benchmark(epochs: int = 60, batch_size: int = 256, show: bool = True) -> None:
    """Запускает сравнение трёх методов и строит графики."""
    device = get_device()
    print(f"Устройство вычислений: {device} | PyTorch: {torch.__version__}")
    set_seed(42)

    train_loader, X_val, y_val, X_test, y_test = load_magic_data(
        batch_size=batch_size, seed=42, device=device
    )
    base_model = MagicTabularResNet(
        in_features=10, hidden_dim=256, num_blocks=3, dropout=0.25
    )

    methods = ["AdamW + Cosine", "Schedule-Free AdamW", "Muon + AdamW"]
    results = {}

    for name in methods:
        results[name] = train_experiment(
            name,
            base_model,
            train_loader,
            X_val,
            y_val,
            X_test,
            y_test,
            epochs=epochs,
            device=device,
        )

    # -----------------------------------------------------------------------
    # Сводная таблица по лучшим чекпойнтам на независимом тесте
    # -----------------------------------------------------------------------
    rows = []
    for name, res in results.items():
        rows.append(
            [
                name,
                f"{res['best_epoch']}",
                f"{res['roc_auc']:.4f}",
                f"{res['pr_auc']:.4f}",
                f"{res['hadron_rej']:.2f}%",
                f"{res['q_factor']:.2f}",
                f"{res['time']:.2f}",
            ]
        )
    print_table(
        [
            "Метод",
            "Пик эпоха",
            "Test ROC-AUC",
            "Test PR-AUC",
            "Отсев адронов (80% γ)",
            "Q-фактор",
            "Время, с",
        ],
        rows,
    )

    _plot(results, show=show)


def _plot(results: dict, *, show: bool) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

    # Панель 1: Сходимость BCE Loss на обучении
    ax = axes[0]
    for name, res in results.items():
        ax.plot(res["train_loss_hist"], label=name, color=_COLORS[name], linewidth=1.8)
    ax.set_title("Сходимость BCE Loss (обучение)")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Binary Cross-Entropy")
    style_grid(ax)
    ax.legend()

    # Панель 2: Валидационный ROC-AUC и отметка лучшей эпохи
    ax = axes[1]
    epochs_axis = np.arange(1, len(results["AdamW + Cosine"]["val_auc_hist"]) + 1)
    for name, res in results.items():
        ax.plot(
            epochs_axis,
            res["val_auc_hist"],
            label=name,
            color=_COLORS[name],
            linewidth=1.8,
        )
        best_ep = res["best_epoch"]
        ax.scatter(
            best_ep,
            res["best_val_auc"],
            color=_COLORS[name],
            edgecolor="black",
            zorder=5,
            s=45,
        )
    ax.set_title("Динамика ROC-AUC на валидации (● — пик)")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Validation ROC-AUC")
    style_grid(ax)
    ax.legend()

    # Панель 3: Астрофизическая кривая подавления фона на независимом тесте
    ax = axes[2]
    for name, res in results.items():
        mask = res["tpr"] >= 0.5
        ax.plot(
            res["tpr"][mask] * 100.0,
            (1.0 - res["fpr"][mask]) * 100.0,
            label=f"{name} (AUC={res['roc_auc']:.3f})",
            color=_COLORS[name],
            linewidth=1.8,
        )
    ax.axvline(
        80.0, color="gray", linestyle="--", alpha=0.7, label="Порог 80% γ-квантов"
    )
    ax.set_title("Подавление адронного фона (Test, best ckpt)")
    ax.set_xlabel("Эффективность отбора γ-квантов (%)")
    ax.set_ylabel("Отсеянный адронный фон (%)")
    style_grid(ax)
    ax.legend()

    save_figure(fig, _FIG_PATH, show=show)


if __name__ == "__main__":
    run_benchmark()
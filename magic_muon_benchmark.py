import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from schedulefree import AdamWScheduleFree
from sklearn.datasets import fetch_openml
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Загрузка и стратифицированное разделение данных (Train / Val / Test)
# ---------------------------------------------------------------------------
def load_magic_data(batch_size: int = 256, seed: int = 42):
    X_df, y_ser = fetch_openml(data_id=1120, return_X_y=True, as_frame=True)
    X = X_df.to_numpy(dtype=np.float32)

    labels = y_ser.astype(str).str.strip().str.strip("'\"").str.lower()
    if "g" in set(labels.unique()):
        y = (labels == "g").to_numpy(dtype=np.float32)
    else:
        gamma_label = labels.value_counts().idxmax()
        y = (labels == gamma_label).to_numpy(dtype=np.float32)

    print(
        f"Загружено событий MAGIC: {len(y)} (гамма-квантов: {int(y.sum())}, адронов: {int(len(y) - y.sum())})"
    )

    # 70% обучение, 15% валидация (выбор лучшего чекпойнта), 15% финальный тест
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train).unsqueeze(1)
    )
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=g
    )

    return (
        train_loader,
        torch.from_numpy(X_val).to(device),
        y_val,
        torch.from_numpy(X_test).to(device),
        y_test,
    )


# ---------------------------------------------------------------------------
# 2. Табличный ResNet с усиленной регуляризацией
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class MagicTabularResNet(nn.Module):
    def __init__(
        self,
        in_features: int = 10,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_features, hidden_dim)
        self.blocks = nn.Sequential(
            *[ResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.in_proj(x)))


# ---------------------------------------------------------------------------
# 3. Оценка метрик и сохранение весов (с учётом режима eval() в ScheduleFree)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_split(
    model: nn.Module, optimizers: list, X_tensor: torch.Tensor, y_np: np.ndarray
):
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


# ---------------------------------------------------------------------------
# 4. Цикл обучения и сравнение оптимизаторов
# ---------------------------------------------------------------------------
def train_experiment(
    name: str,
    base_model: nn.Module,
    train_loader: DataLoader,
    X_val: torch.Tensor,
    y_val: np.ndarray,
    X_test: torch.Tensor,
    y_test: np.ndarray,
    epochs: int = 60,
):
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


def main():
    print(f"Устройство вычислений: {device} | PyTorch: {torch.__version__}")
    torch.manual_seed(42)
    np.random.seed(42)

    train_loader, X_val, y_val, X_test, y_test = load_magic_data(
        batch_size=256, seed=42
    )
    base_model = MagicTabularResNet(
        in_features=10, hidden_dim=256, num_blocks=3, dropout=0.25
    )

    methods = ["AdamW + Cosine", "Schedule-Free AdamW", "Muon + AdamW"]
    results = {}

    for name in methods:
        results[name] = train_experiment(
            name, base_model, train_loader, X_val, y_val, X_test, y_test, epochs=60
        )

    # -----------------------------------------------------------------------
    # 5. Сводная таблица по лучшим чекпойнтам на независимом тесте
    # -----------------------------------------------------------------------
    header = (
        f"{'Метод':<21} | {'Пик эпоха':<9} | {'Test ROC-AUC':<12} | {'Test PR-AUC':<11} | "
        f"{'Отсев адронов (80% γ)':<22} | {'Q-фактор':<9} | {'Время, с':<8}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, res in results.items():
        print(
            f"{name:<21} | {res['best_epoch']:<9d} | {res['roc_auc']:<12.4f} | "
            f"{res['pr_auc']:<11.4f} | {res['hadron_rej']:<21.2f}% | {res['q_factor']:<9.2f} | {res['time']:<8.2f}"
        )

    # -----------------------------------------------------------------------
    # 6. Отрисовка графиков для статьи
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    colors = {
        "AdamW + Cosine": "#d95f02",
        "Schedule-Free AdamW": "#1b9e77",
        "Muon + AdamW": "#7570b3",
    }

    # Панель 1: Сходимость BCE Loss на обучении
    ax = axes[0]
    for name, res in results.items():
        ax.plot(res["train_loss_hist"], label=name, color=colors[name], linewidth=1.8)
    ax.set_title("Сходимость BCE Loss (обучение)")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Binary Cross-Entropy")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()

    # Панель 2: Валидационный ROC-AUC и отметка лучшей эпохи
    ax = axes[1]
    epochs_axis = np.arange(1, len(results["AdamW + Cosine"]["val_auc_hist"]) + 1)
    for name, res in results.items():
        ax.plot(
            epochs_axis,
            res["val_auc_hist"],
            label=name,
            color=colors[name],
            linewidth=1.8,
        )
        best_ep = res["best_epoch"]
        ax.scatter(
            best_ep,
            res["best_val_auc"],
            color=colors[name],
            edgecolor="black",
            zorder=5,
            s=45,
        )
    ax.set_title("Динамика ROC-AUC на валидации (● — пик)")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Validation ROC-AUC")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()

    # Панель 3: Астрофизическая кривая подавления фона на независимом тесте (лучший чекпойнт)
    ax = axes[2]
    for name, res in results.items():
        mask = res["tpr"] >= 0.5
        ax.plot(
            res["tpr"][mask] * 100.0,
            (1.0 - res["fpr"][mask]) * 100.0,
            label=f"{name} (AUC={res['roc_auc']:.3f})",
            color=colors[name],
            linewidth=1.8,
        )
    ax.axvline(
        80.0, color="gray", linestyle="--", alpha=0.7, label="Порог 80% γ-квантов"
    )
    ax.set_title("Подавление адронного фона (Test, best ckpt)")
    ax.set_xlabel("Эффективность отбора γ-квантов (%)")
    ax.set_ylabel("Отсеянный адронный фон (%)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()

    plt.tight_layout()
    plt.savefig("magic_muon_benchmark.png")
    print("\nГрафик сохранён в файл: magic_muon_benchmark.png")
    plt.show()


if __name__ == "__main__":
    main()

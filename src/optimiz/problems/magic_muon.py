"""Данные телескопа MAGIC: гамма-кванты против адронов (OpenML id=1120)."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def load_magic_data(
    batch_size: int = 256,
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[DataLoader, torch.Tensor, np.ndarray, torch.Tensor, np.ndarray]:
    """Загружает и стратифицированно делит данные (Train / Val / Test).

    Возвращает ``(train_loader, X_val, y_val, X_test, y_test)``.
    """
    X_df, y_ser = fetch_openml(data_id=1120, return_X_y=True, as_frame=True)
    X = X_df.to_numpy(dtype=np.float32)

    labels = y_ser.astype(str).str.strip().str.strip("'\"").str.lower()
    if "g" in set(labels.unique()):
        y = (labels == "g").to_numpy(dtype=np.float32)
    else:
        gamma_label = labels.value_counts().idxmax()
        y = (labels == gamma_label).to_numpy(dtype=np.float32)

    print(
        f"Загружено событий MAGIC: {len(y)} "
        f"(гамма-квантов: {int(y.sum())}, адронов: {int(len(y) - y.sum())})"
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

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return (
        train_loader,
        torch.from_numpy(X_val).to(device),
        y_val,
        torch.from_numpy(X_test).to(device),
        y_test,
    )
# optimiz — бенчмарки методов оптимизации

Три сравнительных эксперимента по методам оптимизации в научных задачах
на PyTorch. Каждый бенчмарк печатает сводную таблицу результатов и строит
трёхпанельный график для статьи (сохраняется в `figures/`).

| Бенчмарк | Задача | Сравниваемые методы |
|---|---|---|
| `lane_emden` | PINN: уравнение Лейна — Эмдена (n = 1) | AdamW · AdamW + L-BFGS · SOAP |
| `magic_muon` | Классификация γ/адроны MAGIC (OpenML 1120) | AdamW + Cosine · Schedule-Free AdamW · Muon + AdamW |
| `supernova` | Космология: каталог сверхновых Union 2.1, KKT | AdamW · L-BFGS · Augmented Lagrangian |

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Запуск

Любым из способов:

```bash
# через установленные консольные скрипты
optimiz-lane-emden
optimiz-magic-muon
optimiz-supernova

# или как модули
python -m optimiz.experiments.lane_emden
python -m optimiz.experiments.magic_muon
python -m optimiz.experiments.supernova_lagrange

# или через Make
make lane-emden magic-muon supernova
```

Для быстрого Smoke-прогона Лейна — Эмдена (мало шагов, без показов):

```python
from optimiz.experiments.lane_emden import run_benchmark
run_benchmark(total_steps=100, warmup_steps=50, lbfgs_steps=50, hidden_dim=16, show=False)
```

## Тесты

```bash
pytest            # быстрые unit-тесты (без загрузки данных и обучения)
```

## Архитектура

```
src/optimiz/
├── config.py            # устройство, точность float64, seed
├── plotting.py          # палитра, стиль сетки, сохранение фигур
├── reporting.py         # печать сравнительных таблиц
├── models/              # архитектуры сетей
│   ├── stellar_pinn.py      # StellarPINN (Лейн — Эмден)
│   └── tabular_resnet.py    # MagicTabularResNet (MAGIC)
├── optimizers/          # кастомные оптимизаторы
│   └── soap.py              # ReferenceSOAP (Shampoo + Adam в собственном базисе)
├── problems/            # физика задач и данные
│   ├── lane_emden.py        # невязка ОДУ, BC, аналитика sin(ξ)/ξ, сетки
│   ├── magic_muon.py        # загрузка и сплиты данных MAGIC
│   └── supernova.py         # каталог Union 2.1, модель Фридмана, chi2
└── experiments/         # оркестрация: циклы обучения, таблицы, графики
    ├── lane_emden.py
    ├── magic_muon.py
    └── supernova_lagrange.py
```

Принципы разделения:

* **models / optimizers / problems** — переиспользуемые строительные блоки;
  не знают ничего о конкретном бенчмарке.
* **experiments** — только оркестрация: инициализация, циклы обучения,
  сравнение методов, вывод таблиц и графиков.
* **config / plotting / reporting** — сквозная инфраструктура
  (device, dtype, seed, стилизация фигур, печать таблиц).

## Замечания по воспроизводимости

* Лейн — Эмден и сверхновые работают в `float64` (требование L-BFGS
  со Строгим Вольфе и PINN-невязок); MAGIC — `float32` (данные OpenML).
* Seed фиксируется через `optimiz.config.set_seed`.
* Каталог Union 2.1 грузится по сети; при недоступности автоматически
  строится синтетический аналог с той же статистикой.
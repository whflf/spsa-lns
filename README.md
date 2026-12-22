# spsa-lns

Исследование робастных методов локализации для UWB-TDOA системы на ESP32-S2.

Сравнение нескольких подходов (LM с защитами из прошивки, градиентный спуск,
SPSA, EKF) в контролируемых сценариях — чистые данные, NLOS-выбросы,
потери пакетов, дрейф часов — плюс воспроизведение логов со стенда через
те же решатели.

## Быстрый старт

```bash
pip install -e ".[plot,dev]"
spsa-lns sweep experiments/sweep_default.yaml
```

Результат ляжет в `data/results/sweep_default.csv`.

Посмотреть доступные методы и сценарии:

```bash
spsa-lns list-methods
spsa-lns list-scenarios
```

Прогнать реальный лог со стенда через набор решателей:

```bash
spsa-lns replay data/logs/tag_20261211.log data/anchors.json
```

## Документация

- [docs/architecture.md](docs/architecture.md) — как устроен пакет, как добавить метод или сценарий
- [docs/methods.md](docs/methods.md) — описание всех решателей
- [docs/scenarios.md](docs/scenarios.md) — описание всех моделей шума
- [docs/metrics.md](docs/metrics.md) — что считается в метриках прогона

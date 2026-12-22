# Архитектура пакета

## Слои пакета

```
model.py          ← геометрия, псевдодальности, якобиан, траектории
  ▲
methods/          ← решатели: LM-firmware, GD, GD-H, SPSA, SPSA-H, EKF
scenarios/        ← источники шума: гауссов, выбросы, NLOS, потери, drift
io/               ← чтение логов со стенда, запись результатов
  ▲
metrics.py        ← score() и aggregate_runs()
  ▲
runners.py        ← Monte-Carlo-свип и replay
  ▲
cli.py            ← обёртка click, точка входа `spsa-lns`
```

Нижние слои не знают о верхних. CLI — тонкий слой поверх `runners.py`.

## Как добавить метод

1. Создать файл `src/spsa_lns/methods/my_method.py`.
2. Унаследовать от `Method` (для stateless-методов) или
   `IterativeBase` (если нужна память между циклами и warm start).
3. Поставить декоратор `@register("MyMethod")` над классом.
4. Реализовать `step(observed, present)`.
5. Дописать модуль, добавить его в `docs/methods.md`, прогнать
   `pytest` — параметризованные тесты автоматически его увидят.

## Как добавить источник шума

1. Создать файл `src/spsa_lns/scenarios/my_source.py`.
2. Унаследовать от `NoiseSource`.
3. Поставить `@register("my_source")` и использовать `@dataclass`
   для параметров.
4. Реализовать
   `apply(observed, present, truth, rng) -> (observed', present')`.
5. Добавить в `docs/scenarios.md`, прогнать тесты.

Сценарии в YAML собираются из таких блоков:

```yaml
my_scenario:
  - {kind: gaussian, sd_m: 0.08}
  - {kind: my_source, my_param: 42}
```

Никаких изменений в коде за пределами нового файла не требуется.

## Как добавить эксперимент

Создаётся YAML в `experiments/`, запускается командой `spsa-lns sweep experiments/my_exp.yaml`.

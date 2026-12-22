# Источники шума и сценарии

Сценарий — это список независимых источников шума, применяемых по
очереди к чистым псевдодальностям. Собирается в YAML:

```yaml
my_scenario:
  - {kind: gaussian, sd_m: 0.08}
  - {kind: outliers, fraction: 0.10}
```

## Регистрационные имена

| `kind` | класс | что делает | параметры |
|---|---|---|---|
| `gaussian` | `GaussianNoise` | Добавляет `N(0, σ²)` к каждой псевдодальности | `sd_m=0.08` |
| `outliers` | `ExponentialOutliers` | Доля `p` замеров получает экспоненциальную положительную добавку | `fraction=0.15`, `mean_m=0.8` |
| `nlos_bursts` | `MarkovBursts` | Двухсостоянный Марков: якорь переходит в NLOS, добавляет постоянную ошибку, выходит обратно | `enter_prob=0.004`, `mean_dwell_s=1.5`, `extra_m=0.8` |
| `packet_loss` | `PacketLoss` | Доля `p` замеров пропадает (NaN, present=False) | `fraction=0.2` |
| `clock_drift` | `LinearClockDrift` | Каждому якорю приписывается своя линейная скорость дрейфа часов | `sd_ns=5.0` |

## Готовые сценарии в `experiments/sweep_default.yaml`

- `clean` — только гауссов шум
- `outliers_5`, `outliers_15` — + случайные выбросы
- `nlos_bursts`, `nlos_bursts_heavy` — + серийные блокировки якорей
- `packet_loss_20`, `packet_loss_40` — + потери пакетов
- `clock_drift` — + дрейф часов
- `combined_hard` — сразу всё: шум, выбросы, потери, серии NLOS

Любой из них можно отредактировать в YAML и собрать свой из
кубиков.

## Как добавить свой источник

См. [architecture.md](architecture.md#как-добавить-источник-шума).

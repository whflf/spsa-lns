from __future__ import annotations

from dataclasses import dataclass

from spsa_lns.scenarios.base import NoiseSource
from spsa_lns.scenarios.registry import register


@register("outliers")
@dataclass
class ExponentialOutliers(NoiseSource):
    fraction: float = 0.15
    mean_m: float = 0.8

    def apply(self, observed, present, truth, rng):
        mask = rng.random(observed.shape) < self.fraction
        offsets = rng.exponential(self.mean_m, size=observed.shape)
        observed = observed.copy()
        observed[mask] += offsets[mask]
        return observed, present

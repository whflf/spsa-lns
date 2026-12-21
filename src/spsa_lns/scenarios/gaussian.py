from __future__ import annotations

from dataclasses import dataclass

from spsa_lns.scenarios.base import NoiseSource
from spsa_lns.scenarios.registry import register


@register("gaussian")
@dataclass
class GaussianNoise(NoiseSource):
    sd_m: float = 0.08

    def apply(self, observed, present, truth, rng):
        noise = rng.normal(0.0, self.sd_m, size=observed.shape)
        return observed + noise, present

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spsa_lns.model import LIGHT_METRES_PER_NS
from spsa_lns.scenarios.base import NoiseSource
from spsa_lns.scenarios.registry import register


@register("clock_drift")
@dataclass
class LinearClockDrift(NoiseSource):
    sd_ns: float = 5.0

    def apply(self, observed, present, truth, rng):
        n_anchors = observed.shape[1]
        rates = rng.normal(0.0, self.sd_ns * LIGHT_METRES_PER_NS, size=n_anchors)
        time_fraction = np.linspace(0.0, 1.0, observed.shape[0])
        return observed + time_fraction[:, None] * rates[None, :], present

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spsa_lns.scenarios.base import NoiseSource
from spsa_lns.scenarios.registry import register


@register("packet_loss")
@dataclass
class PacketLoss(NoiseSource):
    fraction: float = 0.2

    def apply(self, observed, present, truth, rng):
        observed = observed.copy()
        present = present.copy()
        drop = rng.random(observed.shape) < self.fraction
        observed[drop] = np.nan
        present[drop] = False
        return observed, present

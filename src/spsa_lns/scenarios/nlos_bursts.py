from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spsa_lns.model import CYCLE_SECONDS
from spsa_lns.scenarios.base import NoiseSource
from spsa_lns.scenarios.registry import register


@register("nlos_bursts")
@dataclass
class MarkovBursts(NoiseSource):
    enter_prob: float = 0.004
    mean_dwell_s: float = 1.5
    extra_m: float = 0.8

    def apply(self, observed, present, truth, rng):
        cycles, n_anchors = observed.shape
        p_enter = self.enter_prob
        p_exit = CYCLE_SECONDS / max(self.mean_dwell_s, 1e-6)
        state = np.zeros(n_anchors, dtype=bool)
        observed = observed.copy()
        for k in range(cycles):
            for a in range(n_anchors):
                if state[a]:
                    if rng.random() < p_exit:
                        state[a] = False
                else:
                    if rng.random() < p_enter:
                        state[a] = True
                if state[a]:
                    observed[k, a] += self.extra_m
        return observed, present

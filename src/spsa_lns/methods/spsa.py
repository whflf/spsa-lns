from __future__ import annotations

from typing import Optional

import numpy as np

from spsa_lns.methods._losses import huber_value
from spsa_lns.methods.base import IterativeBase
from spsa_lns.methods.registry import register
from spsa_lns.model import ANCHORS, TAG_HEIGHT


@register("SPSA")
class SPSA(IterativeBase):
    def __init__(
        self,
        anchors: np.ndarray = ANCHORS,
        *,
        probe: float = 0.005,
        n_perturbations: int = 4,
        **kwargs,
    ):
        super().__init__(anchors, **kwargs)
        self.probe = probe
        self.n_perturbations = n_perturbations
        self.rng = np.random.default_rng(0)

    def set_seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def _objective(self, theta: np.ndarray, observed: np.ndarray, present: np.ndarray) -> float:
        ap = self.anchors
        dxy = theta[:2] - ap[present, :2]
        dz = TAG_HEIGHT - ap[present, 2]
        d = np.sqrt(np.sum(dxy ** 2, axis=-1) + dz ** 2)
        residuals = d + theta[2] - observed[present]
        if self.loss == "huber":
            return float(huber_value(residuals, self.huber_delta).sum())
        return float((residuals ** 2).sum())

    def step(self, observed: np.ndarray, present: np.ndarray) -> Optional[np.ndarray]:
        self.last_was_fresh = False
        if present.sum() < 2:
            return self.position
        if self.theta is None:
            self._warm_start(observed, present)
        self.n_fresh += 1
        self.last_was_fresh = True

        c = self.probe
        c_vec = np.array([c, c, c * self.bias_step_scale])
        a_vec = np.array([self.alpha, self.alpha, self.alpha * self.bias_step_scale])

        for _ in range(self.iters_per_cycle):
            grad = np.zeros(3)
            for _ in range(self.n_perturbations):
                delta = self.rng.choice([-1.0, 1.0], size=3)
                yp = self._objective(self.theta + c_vec * delta, observed, present)
                ym = self._objective(self.theta - c_vec * delta, observed, present)
                grad += delta * (yp - ym) / (2.0 * c_vec)
            grad /= self.n_perturbations
            if self.grad_clip > 0:
                gnorm = np.linalg.norm(grad)
                if gnorm > self.grad_clip:
                    grad *= self.grad_clip / gnorm
            self.theta = self.theta - a_vec * grad

        return self.position


@register("SPSA-H")
class SPSAHuber(SPSA):
    def __init__(self, anchors: np.ndarray = ANCHORS, *, huber_delta: float = 0.30, **kwargs):
        kwargs.setdefault("loss", "huber")
        super().__init__(anchors, huber_delta=huber_delta, **kwargs)

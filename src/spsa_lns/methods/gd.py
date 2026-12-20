from __future__ import annotations

from typing import Optional

import numpy as np

from spsa_lns.methods._losses import huber_derivative
from spsa_lns.methods.base import IterativeBase
from spsa_lns.methods.registry import register
from spsa_lns.model import ANCHORS, TAG_HEIGHT


@register("GD")
class GD(IterativeBase):
    def step(self, observed: np.ndarray, present: np.ndarray) -> Optional[np.ndarray]:
        self.last_was_fresh = False
        if present.sum() < 2:
            return self.position
        if self.theta is None:
            self._warm_start(observed, present)
        self.n_fresh += 1
        self.last_was_fresh = True

        ap = self.anchors
        a_vec = np.array([self.alpha, self.alpha, self.alpha * self.bias_step_scale])

        for _ in range(self.iters_per_cycle):
            dxy = self.theta[:2] - ap[present, :2]
            dz = TAG_HEIGHT - ap[present, 2]
            d = np.maximum(np.sqrt(np.sum(dxy ** 2, axis=-1) + dz ** 2), 1e-6)
            r = d + self.theta[2] - observed[present]
            dr = huber_derivative(r, self.huber_delta) if self.loss == "huber" else r
            grad = np.array([
                (dr * dxy[:, 0] / d).sum(),
                (dr * dxy[:, 1] / d).sum(),
                dr.sum(),
            ])
            if self.grad_clip > 0:
                gnorm = np.linalg.norm(grad)
                if gnorm > self.grad_clip:
                    grad *= self.grad_clip / gnorm
            self.theta = self.theta - a_vec * grad
        return self.position


@register("GD-H")
class GDHuber(GD):
    def __init__(self, anchors: np.ndarray = ANCHORS, *, huber_delta: float = 0.30, **kwargs):
        kwargs.setdefault("loss", "huber")
        super().__init__(anchors, huber_delta=huber_delta, **kwargs)

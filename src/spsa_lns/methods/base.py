from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from spsa_lns.model import ANCHORS, TAG_HEIGHT


class Method(ABC):
    """Common interface and bookkeeping for every solver."""

    def __init__(self, anchors: np.ndarray = ANCHORS, **_ignored):
        self.anchors = np.asarray(anchors, dtype=float)
        self.n_fresh = 0
        self.last_was_fresh = False

    @abstractmethod
    def step(self, observed: np.ndarray, present: np.ndarray) -> Optional[np.ndarray]:
        """Consume one cycle of measurements; return the xy estimate or ``None``."""

    def set_seed(self, seed: int) -> None:
        """Override in stochastic methods."""


class IterativeBase(Method):
    """
    Shared state for SPSA and gradient descent.

    Keeps the full parameter vector ``θ = (x, y, β)`` between cycles so one
    bad measurement is smoothed out over several iterations.  The warm start
    initialises the position at the centroid of visible anchors and ``β`` at
    the first measurement residual.
    """

    def __init__(
        self,
        anchors: np.ndarray = ANCHORS,
        *,
        alpha: float = 0.04,
        bias_step_scale: float = 2.0,
        grad_clip: float = 20.0,
        iters_per_cycle: int = 4,
        loss: str = "quadratic",
        huber_delta: float = 0.30,
        **kwargs,
    ):
        super().__init__(anchors, **kwargs)
        self.alpha = alpha
        self.bias_step_scale = bias_step_scale
        self.grad_clip = grad_clip
        self.iters_per_cycle = iters_per_cycle
        self.loss = loss
        self.huber_delta = huber_delta
        self.theta: Optional[np.ndarray] = None

    @property
    def position(self) -> Optional[np.ndarray]:
        if self.theta is None:
            return None
        return np.array([self.theta[0], self.theta[1]])

    def _warm_start(self, observed: np.ndarray, present: np.ndarray) -> None:
        ap = self.anchors
        centre = ap[present, :2].mean(axis=0)
        dz = TAG_HEIGHT - ap[present, 2]
        dxy = centre - ap[present, :2]
        d = np.sqrt(np.sum(dxy ** 2, axis=-1) + dz ** 2)
        beta0 = float(np.mean(observed[present] - d))
        self.theta = np.array([centre[0], centre[1], beta0])

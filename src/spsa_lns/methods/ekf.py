from __future__ import annotations

from typing import Optional

import numpy as np

from spsa_lns.methods.base import Method
from spsa_lns.methods.registry import register
from spsa_lns.model import ANCHORS, CYCLE_SECONDS, TAG_HEIGHT


@register("EKF")
class EKF(Method):
    def __init__(
        self,
        anchors: np.ndarray = ANCHORS,
        *,
        dt: float = CYCLE_SECONDS,
        sigma_meas: float = 0.10,
        sigma_a: float = 0.3,
        sigma_beta: float = 0.001,
        **kwargs,
    ):
        super().__init__(anchors, **kwargs)
        self.dt = dt
        self.sigma_meas = sigma_meas
        self.sigma_a = sigma_a
        self.sigma_beta = sigma_beta
        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None

    @property
    def position(self) -> Optional[np.ndarray]:
        return None if self.x is None else np.array([self.x[0], self.x[2]])

    def _warm_start(self, observed: np.ndarray, present: np.ndarray) -> None:
        ap = self.anchors
        centre = ap[present, :2].mean(axis=0)
        dz = TAG_HEIGHT - ap[present, 2]
        dxy = centre - ap[present, :2]
        d = np.sqrt(np.sum(dxy ** 2, axis=-1) + dz ** 2)
        beta0 = float(np.mean(observed[present] - d))
        self.x = np.array([centre[0], 0.0, centre[1], 0.0, beta0])
        self.P = np.diag([0.5 ** 2, 0.1 ** 2, 0.5 ** 2, 0.1 ** 2, 1.0 ** 2])

    def _predict(self) -> None:
        dt = self.dt
        F = np.eye(5)
        F[0, 1] = dt
        F[2, 3] = dt
        self.x = F @ self.x
        Q = np.zeros((5, 5))
        Q[1, 1] = (self.sigma_a * dt) ** 2
        Q[3, 3] = (self.sigma_a * dt) ** 2
        Q[4, 4] = self.sigma_beta ** 2
        self.P = F @ self.P @ F.T + Q

    def step(self, observed: np.ndarray, present: np.ndarray) -> Optional[np.ndarray]:
        self.last_was_fresh = False
        if present.sum() < 3:
            return self.position
        if self.x is None:
            self._warm_start(observed, present)
        else:
            self._predict()

        ap = self.anchors
        idx = np.where(present)[0]
        px, py, beta = self.x[0], self.x[2], self.x[4]
        h = np.empty(len(idx))
        H = np.zeros((len(idx), 5))
        for k, i in enumerate(idx):
            dx = px - ap[i, 0]
            dy = py - ap[i, 1]
            dz = TAG_HEIGHT - ap[i, 2]
            d = max(np.sqrt(dx * dx + dy * dy + dz * dz), 1e-6)
            h[k] = d + beta
            H[k, 0] = dx / d
            H[k, 2] = dy / d
            H[k, 4] = 1.0
        y = observed[idx] - h
        R = (self.sigma_meas ** 2) * np.eye(len(idx))
        S = H @ self.P @ H.T + R
        try:
            K = self.P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return self.position
        self.x = self.x + K @ y
        self.P = (np.eye(5) - K @ H) @ self.P
        self.n_fresh += 1
        self.last_was_fresh = True
        return self.position

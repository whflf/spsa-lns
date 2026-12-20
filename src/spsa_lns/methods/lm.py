from __future__ import annotations

from typing import Optional

import numpy as np

from spsa_lns.methods.base import Method
from spsa_lns.methods.registry import register
from spsa_lns.model import ANCHORS, TAG_HEIGHT


@register("LM-firmware")
class LMFirmware(Method):
    def __init__(
        self,
        anchors: np.ndarray = ANCHORS,
        *,
        max_iters: int = 40,
        lambda0: float = 0.001,
        max_rms: float = 0.30,
        bbox_margin: float = 0.05,
        n_starts: int = 5,
        **kwargs,
    ):
        super().__init__(anchors, **kwargs)
        self.max_iters = max_iters
        self.lambda0 = lambda0
        self.max_rms = max_rms
        self.bbox_margin = bbox_margin
        self.n_starts = n_starts
        self.last_pos: Optional[np.ndarray] = None

    @property
    def position(self) -> Optional[np.ndarray]:
        return None if self.last_pos is None else self.last_pos.copy()

    def _residual_and_jacobian(self, p: np.ndarray, present: np.ndarray):
        ap = self.anchors
        dxy = p - ap[present, :2]
        dz = TAG_HEIGHT - ap[present, 2]
        d = np.maximum(np.sqrt(np.sum(dxy ** 2, axis=-1) + dz ** 2), 1e-6)
        J = dxy / d[:, None]
        # Reference is anchor 0 of the visible set.
        d_ref, J_ref = d[0], J[0]
        mask = np.arange(len(d)) != 0
        return d[mask] - d_ref, J[mask] - J_ref[None, :]

    def _run_lm(self, p0: np.ndarray, drho: np.ndarray, present: np.ndarray):
        p = p0.copy()
        lam = self.lambda0
        for _ in range(self.max_iters):
            model_diff, J = self._residual_and_jacobian(p, present)
            r = model_diff - drho
            A = J.T @ J + lam * np.eye(2)
            try:
                dp = np.linalg.solve(A, -J.T @ r)
            except np.linalg.LinAlgError:
                break
            p_new = p + dp
            model_diff_new, _ = self._residual_and_jacobian(p_new, present)
            r_new = model_diff_new - drho
            if np.sum(r_new ** 2) < np.sum(r ** 2):
                p = p_new
                lam = max(lam * 0.3, 1e-9)
            else:
                lam = min(lam * 3.0, 1e8)
            if np.linalg.norm(dp) < 1e-6:
                break
        final_mdiff, _ = self._residual_and_jacobian(p, present)
        rms = float(np.sqrt(np.mean((final_mdiff - drho) ** 2)))
        return p, rms

    def step(self, observed: np.ndarray, present: np.ndarray) -> Optional[np.ndarray]:
        self.last_was_fresh = False
        if present.sum() < 3:
            return self.position

        ap = self.anchors
        visible = ap[present]
        rho = observed[present]
        drho = rho[1:] - rho[0]

        # ---- Gate 1. Physical sanity on Δρ ----
        # |Δρ_i| ≤ ‖A_i − A_0‖ + max_rms
        base_lengths = np.linalg.norm(visible[1:] - visible[0], axis=1)
        if np.any(np.abs(drho) > base_lengths + self.max_rms):
            return self.position

        # ---- Gate 2. Multi-start inside the anchor bounding box ----
        xmin, xmax = ap[:, 0].min(), ap[:, 0].max()
        ymin, ymax = ap[:, 1].min(), ap[:, 1].max()
        seeds = [
            (0.5, 0.5),
            (0.25, 0.25),
            (0.25, 0.75),
            (0.75, 0.25),
            (0.75, 0.75),
        ][: self.n_starts]

        best_p: Optional[np.ndarray] = None
        best_rms = np.inf
        for sx, sy in seeds:
            p0 = np.array([xmin + sx * (xmax - xmin), ymin + sy * (ymax - ymin)])
            p, rms = self._run_lm(p0, drho, present)
            if not (
                xmin - self.bbox_margin <= p[0] <= xmax + self.bbox_margin
                and ymin - self.bbox_margin <= p[1] <= ymax + self.bbox_margin
            ):
                continue
            if rms < best_rms:
                best_rms = rms
                best_p = p

        if best_p is None:
            return self.position

        # ---- Gate 3. Residual gate on the best solution ----
        if best_rms > self.max_rms:
            return self.position

        self.last_pos = best_p
        self.n_fresh += 1
        self.last_was_fresh = True
        return self.position

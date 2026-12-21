from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class NoiseSource(ABC):
    """One perturbation of the measurement stream."""

    @abstractmethod
    def apply(
        self,
        observed: np.ndarray,
        present: np.ndarray,
        truth: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return a possibly-modified ``(observed, present)``."""

from __future__ import annotations

import numpy as np


def huber_value(r: np.ndarray, delta: float) -> np.ndarray:
    absr = np.abs(r)
    return np.where(absr < delta, 0.5 * r ** 2, delta * (absr - 0.5 * delta))


def huber_derivative(r: np.ndarray, delta: float) -> np.ndarray:
    return np.where(np.abs(r) < delta, r, delta * np.sign(r))

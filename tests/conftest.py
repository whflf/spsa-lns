from __future__ import annotations

import numpy as np
import pytest

from spsa_lns.model import ANCHORS, pseudoranges, stationary_truth


@pytest.fixture
def anchors():
    return ANCHORS.copy()


@pytest.fixture
def stationary_measurements():
    """Clean measurements from a stationary tag at (2, 2)."""
    truth = stationary_truth(60)
    observed = pseudoranges(truth)
    present = np.ones(observed.shape, dtype=bool)
    return truth, observed, present

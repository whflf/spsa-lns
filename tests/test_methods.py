from __future__ import annotations

import numpy as np
import pytest

import spsa_lns.methods  # noqa: F401 — triggers registration
from spsa_lns.methods.registry import all_methods, get
from spsa_lns.model import ANCHORS, pseudoranges, stationary_truth

METHOD_NAMES = all_methods()


@pytest.mark.parametrize("method_name", METHOD_NAMES)
def test_registry_contains_method(method_name):
    assert get(method_name) is not None


@pytest.mark.parametrize("method_name", METHOD_NAMES)
def test_converges_on_clean_data(method_name):
    truth = stationary_truth(200)
    rng = np.random.default_rng(42)
    observed = pseudoranges(truth) + rng.normal(0.0, 0.03, size=(200, 4))
    present = np.ones(observed.shape, dtype=bool)

    method = get(method_name)(anchors=ANCHORS)
    method.set_seed(42)
    last = None
    for k in range(200):
        out = method.step(observed[k], present[k])
        if out is not None:
            last = out
    assert last is not None, f"{method_name} produced no estimate at all"
    err = float(np.linalg.norm(last - truth[-1, :2]))
    assert err < 0.2, f"{method_name} did not converge: err={err:.3f} m"


@pytest.mark.parametrize("method_name", METHOD_NAMES)
def test_handles_missing_anchor(method_name):
    truth = stationary_truth(50)
    observed = pseudoranges(truth)
    present = np.ones(observed.shape, dtype=bool)
    present[:, 0] = False
    observed[:, 0] = np.nan

    method = get(method_name)(anchors=ANCHORS)
    method.set_seed(0)
    for k in range(50):
        method.step(observed[k], present[k])

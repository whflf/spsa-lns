from __future__ import annotations

import numpy as np
import pytest

import spsa_lns.scenarios  # noqa: F401 — triggers registration
from spsa_lns.model import pseudoranges, stationary_truth
from spsa_lns.scenarios.registry import all_sources, build, get

SOURCE_NAMES = all_sources()


@pytest.mark.parametrize("kind", SOURCE_NAMES)
def test_registry_contains_source(kind):
    assert get(kind) is not None


@pytest.mark.parametrize("kind", SOURCE_NAMES)
def test_source_preserves_shape(kind):
    truth = stationary_truth(50)
    observed = pseudoranges(truth)
    present = np.ones(observed.shape, dtype=bool)
    source = get(kind)()
    rng = np.random.default_rng(0)
    out_obs, out_present = source.apply(observed, present, truth, rng)
    assert out_obs.shape == observed.shape
    assert out_present.shape == present.shape
    assert out_present.dtype == bool


def test_build_composes_in_order():
    spec = [
        {"kind": "gaussian", "sd_m": 0.05},
        {"kind": "outliers", "fraction": 0.1},
    ]
    sources = build(spec)
    assert len(sources) == 2
    assert sources[0].__class__._kind == "gaussian"
    assert sources[1].__class__._kind == "outliers"
    assert sources[0].sd_m == 0.05
    assert sources[1].fraction == 0.1


def test_gaussian_changes_observations_but_not_mask():
    truth = stationary_truth(20)
    observed = pseudoranges(truth)
    present = np.ones(observed.shape, dtype=bool)
    source = get("gaussian")(sd_m=0.1)
    out_obs, out_present = source.apply(
        observed, present, truth, np.random.default_rng(0)
    )
    assert not np.allclose(out_obs, observed)
    assert out_present.all()


def test_packet_loss_sets_nan_and_present_false():
    truth = stationary_truth(100)
    observed = pseudoranges(truth)
    present = np.ones(observed.shape, dtype=bool)
    source = get("packet_loss")(fraction=0.5)
    out_obs, out_present = source.apply(
        observed, present, truth, np.random.default_rng(0)
    )
    # Dropped entries should have NaN values and present=False in lockstep.
    assert np.array_equal(np.isnan(out_obs), ~out_present)
    # With fraction 0.5 and 400 entries, drops should be between 30% and 70%.
    frac = (~out_present).mean()
    assert 0.3 < frac < 0.7

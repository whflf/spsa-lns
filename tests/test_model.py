from __future__ import annotations

import numpy as np

from spsa_lns.model import (
    ANCHORS,
    circular_motion,
    jacobian,
    pseudoranges,
    ranges_and_displacements,
    stationary_truth,
)


def test_anchors_shape():
    assert ANCHORS.shape == (4, 3)


def test_pseudorange_matches_hand_calculation():
    state = np.array([[2.0, 2.0, 0.5]])
    expected = np.linalg.norm(ANCHORS - [2.0, 2.0, 1.0], axis=1) + 0.5

    assert np.allclose(pseudoranges(state)[0], expected)


def test_jacobian_wrt_beta_is_one():
    state = np.array([[1.0, 1.5, 0.3]])
    ranges, horizontal = ranges_and_displacements(state)
    J = jacobian(ranges, horizontal)

    assert np.allclose(J[0, :, 2], 1.0)


def test_stationary_truth_is_constant():
    truth = stationary_truth(10, position=(1.0, 2.5))

    assert truth.shape == (10, 3)
    assert np.allclose(truth, truth[0])


def test_circular_trajectory_closes_approximately():
    truth, tangents = circular_motion(cycles=200, speed=0.3, radius=1.5)
    radii = np.linalg.norm(truth[:, :2] - [2.0, 2.0], axis=1)

    assert np.allclose(radii, 1.5, atol=1e-10)

    norms = np.linalg.norm(tangents, axis=1)

    assert np.allclose(norms, 1.0)

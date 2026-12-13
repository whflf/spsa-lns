"""
The scene is a 4 × 4 m room with 4 anchors in the corners at a height of 2 m
and a tag at a fixed height of 1 m, cycled every 50 ms.  Anchors transmit in a TDMA
slot, the tag passively receives, and each measurement carries a common unknown
clock offset ``β``.
"""
from __future__ import annotations

import numpy as np

ANCHORS = np.array([
    [0.0, 0.0, 2.0],
    [4.0, 0.0, 2.0],
    [4.0, 4.0, 2.0],
    [0.0, 4.0, 2.0],
])
TAG_HEIGHT = 1.0
CYCLE_SECONDS = 0.05
LIGHT_METRES_PER_NS = 0.299792458


def ranges_and_displacements(
    states: np.ndarray,
    anchors: np.ndarray = ANCHORS,
    tag_height: float = TAG_HEIGHT,
) -> tuple[np.ndarray, np.ndarray]:
    horizontal = states[..., None, :2] - anchors[:, :2]
    vertical = tag_height - anchors[:, 2]
    ranges = np.sqrt(np.sum(horizontal ** 2, axis=-1) + vertical ** 2)
    return ranges, horizontal


def pseudoranges(
    states: np.ndarray,
    anchors: np.ndarray = ANCHORS,
    tag_height: float = TAG_HEIGHT,
) -> np.ndarray:
    ranges, _ = ranges_and_displacements(states, anchors, tag_height)
    return ranges + states[..., 2, None]


def jacobian(ranges: np.ndarray, horizontal: np.ndarray) -> np.ndarray:
    return np.concatenate(
        (horizontal / ranges[..., None], np.ones_like(ranges)[..., None]),
        axis=-1,
    )


def stationary_truth(cycles: int, position=(2.0, 2.0)) -> np.ndarray:
    true_state = np.array([position[0], position[1], 0.0])
    return np.broadcast_to(true_state, (cycles, 3)).copy()


def circular_motion(
    cycles: int,
    speed: float = 0.3,
    radius: float = 1.5,
    centre: tuple[float, float] = (2.0, 2.0),
) -> tuple[np.ndarray, np.ndarray]:
    time = CYCLE_SECONDS * np.arange(cycles + 1)
    angle = time * speed / radius
    truth = np.column_stack((
        centre[0] + radius * np.cos(angle),
        centre[1] + radius * np.sin(angle),
        np.zeros_like(time),
    ))
    tangents = np.column_stack((-np.sin(angle), np.cos(angle)))
    return truth, tangents


"""Extended tests for planar coordinate transformations."""

import math

import numpy as np
import pytest

from ekf_global import (
    se2_mul,
    se2_inv,
    map_to_odom
)


def assert_pose(actual, expected, atol=1e-9):
    """Compare poses while accounting for angle wraparound."""

    actual = np.asarray(actual)
    expected = np.asarray(expected)

    np.testing.assert_allclose(
        actual[:2],
        expected[:2],
        atol=atol,
        rtol=0
    )

    angle_error = (
        actual[2] - expected[2] + math.pi
    ) % (2 * math.pi) - math.pi

    assert abs(angle_error) < atol


def test_identity():

    pose = np.array([3.0, -2.0, 0.7])

    assert_pose(
        se2_mul(pose, np.zeros(3)),
        pose
    )

    assert_pose(
        se2_mul(np.zeros(3), pose),
        pose
    )


def test_inverse_both_directions():

    pose = np.array([4.0, 2.0, 1.3])

    inverse = se2_inv(pose)

    assert_pose(
        se2_mul(pose, inverse),
        np.zeros(3)
    )

    assert_pose(
        se2_mul(inverse, pose),
        np.zeros(3)
    )


def test_double_inverse():

    pose = np.array([2.0, -3.0, -1.7])

    assert_pose(
        se2_inv(se2_inv(pose)),
        pose
    )


def test_rotated_translation():

    a = np.array([1.0, 2.0, math.pi / 2])
    b = np.array([3.0, 0.0, 0.0])

    assert_pose(
        se2_mul(a, b),
        [1.0, 5.0, math.pi / 2]
    )


def test_noncommutative_composition():

    a = np.array([1.0, 0.0, math.pi / 2])
    b = np.array([2.0, 0.0, 0.0])

    ab = se2_mul(a, b)
    ba = se2_mul(b, a)

    assert not np.allclose(ab, ba)

    assert_pose(
        ab,
        [1.0, 2.0, math.pi / 2]
    )

    assert_pose(
        ba,
        [3.0, 0.0, math.pi / 2]
    )


def test_no_global_correction():

    pose = np.array([5.0, -2.0, 1.2])

    correction = map_to_odom(pose, pose)

    assert_pose(correction, np.zeros(3))


def test_negative_translation_correction():

    local = np.array([5.0, 3.0, 0.0])
    global_pose = np.array([4.0, 2.5, 0.0])

    assert_pose(
        map_to_odom(global_pose, local),
        [-1.0, -0.5, 0.0]
    )


def test_pure_heading_correction():

    local = np.array([0.0, 0.0, 0.0])
    global_pose = np.array([0.0, 0.0, 0.4])

    assert_pose(
        map_to_odom(global_pose, local),
        [0.0, 0.0, 0.4]
    )


def test_rotation_at_nonzero_position():

    local = np.array([2.0, 0.0, 0.0])
    global_pose = np.array([
        2.0, 0.0, math.pi / 2
    ])

    correction = map_to_odom(
        global_pose, local
    )

    assert_pose(
        correction,
        [2.0, -2.0, math.pi / 2]
    )

    assert_pose(
        se2_mul(correction, local),
        global_pose
    )


def test_combined_correction():

    local = np.array([2.0, 1.0, 0.3])

    known_correction = np.array([
        0.5, -0.4, 0.2
    ])

    global_pose = se2_mul(
        known_correction, local
    )

    recovered = map_to_odom(
        global_pose, local
    )

    assert_pose(recovered, known_correction)


def test_angle_wraparound():

    local = np.array([
        1.0, 2.0, math.pi - 0.01
    ])

    global_pose = np.array([
        1.0, 2.0, -math.pi + 0.01
    ])

    correction = map_to_odom(
        global_pose, local
    )

    assert abs(correction[2] - 0.02) < 1e-9

    assert_pose(
        se2_mul(correction, local),
        global_pose
    )


@pytest.mark.parametrize("seed", range(5))
def test_randomized_transform_reconstruction(seed):

    rng = np.random.default_rng(seed)

    for _ in range(200):

        local = rng.uniform(-10, 10, 3)
        global_pose = rng.uniform(-10, 10, 3)

        correction = map_to_odom(
            global_pose, local
        )

        reconstructed = se2_mul(
            correction, local
        )

        assert_pose(
            reconstructed, global_pose
        )


def test_constant_frame_correction_during_motion():

    correction = np.array([
        0.4, -0.3, 0.15
    ])

    for t in np.linspace(0, 10, 101):

        local = np.array([
            t,
            math.sin(t),
            0.1 * t
        ])

        global_pose = se2_mul(
            correction, local
        )

        recovered = map_to_odom(
            global_pose, local
        )

        assert_pose(recovered, correction)


def test_global_correction_preserves_local_pose():

    local = np.array([5.0, 2.0, 0.6])
    original = local.copy()

    global_before = np.array([5.1, 2.1, 0.6])
    global_after = np.array([5.8, 1.7, 0.8])

    before = map_to_odom(
        global_before, local
    )

    after = map_to_odom(
        global_after, local
    )

    np.testing.assert_array_equal(
        local, original
    )

    assert not np.allclose(before, after)

    assert_pose(
        se2_mul(after, local),
        global_after
    )

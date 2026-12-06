
"""Unit tests for deterministic GPS reference."""

import math
import numpy as np
import pytest

from gps_reference import (
    GPSReference,
    simulation_reference,
    rotation_matrix
)


def test_geographic_origin():

    ref = GPSReference()

    np.testing.assert_allclose(
        ref.latlon_to_world(0.0, 0.0),
        [0.0, 0.0],
        atol=1e-8
    )


def test_east_direction():

    ref = GPSReference()

    x, y = ref.latlon_to_world(
        0.0, 0.00001
    )

    assert x > 0
    assert abs(y) < 1e-8


def test_north_direction():

    ref = GPSReference()

    x, y = ref.latlon_to_world(
        0.00001, 0.0
    )

    assert y > 0
    assert abs(x) < 1e-8


def test_geographic_round_trip():

    ref = simulation_reference()

    original = np.array([19.2, -7.5])

    lat, lon = ref.world_to_latlon(
        original
    )

    recovered = ref.latlon_to_world(
        lat, lon
    )

    np.testing.assert_allclose(
        recovered,
        original,
        atol=1e-7
    )


def test_map_origin():

    ref = simulation_reference()

    np.testing.assert_allclose(
        ref.world_to_map([19.02, -5.24]),
        [0.0, 0.0],
        atol=1e-8
    )


def test_forward_direction():

    ref = simulation_reference()

    np.testing.assert_allclose(
        ref.world_to_map([19.02, -6.24]),
        [1.0, 0.0],
        atol=1e-8
    )


def test_left_direction():

    ref = simulation_reference()

    np.testing.assert_allclose(
        ref.world_to_map([20.02, -5.24]),
        [0.0, 1.0],
        atol=1e-8
    )


def test_map_round_trip():

    ref = simulation_reference()

    position = np.array([4.0, -2.0])

    np.testing.assert_allclose(
        ref.world_to_map(
            ref.map_to_world(position)
        ),
        position,
        atol=1e-8
    )


@pytest.mark.parametrize(
    'yaw',
    [0.0, math.pi / 2, -math.pi / 2, math.pi]
)
def test_antenna_compensation(yaw):

    ref = simulation_reference()

    base = np.array([1.5, -0.3])

    antenna = (
        base
        + rotation_matrix(yaw)
        @ ref.antenna_offset
    )

    antenna_world = ref.map_to_world(
        antenna
    )

    lat, lon = ref.world_to_latlon(
        antenna_world
    )

    recovered = ref.gps_to_map(
        lat, lon, yaw
    )

    np.testing.assert_allclose(
        recovered,
        base,
        atol=1e-7
    )


def test_initial_rover_position():

    ref = simulation_reference()

    antenna_world = (
        ref.map_origin
        + rotation_matrix(ref.map_yaw)
        @ ref.antenna_offset
    )

    lat, lon = ref.world_to_latlon(
        antenna_world
    )

    np.testing.assert_allclose(
        ref.gps_to_map(lat, lon, 0.0),
        [0.0, 0.0],
        atol=1e-7
    )


def test_isotropic_covariance():

    ref = simulation_reference()

    C = np.eye(2) * 25.0

    np.testing.assert_allclose(
        ref.covariance_to_map(C),
        C,
        atol=1e-8
    )


def test_anisotropic_covariance():

    ref = simulation_reference()

    C = np.diag([4.0, 9.0])

    expected = np.diag([9.0, 4.0])

    np.testing.assert_allclose(
        ref.covariance_to_map(C),
        expected,
        atol=1e-8
    )


def test_heading_uncertainty():

    ref = simulation_reference()

    C = np.eye(2)

    R = ref.covariance_to_map(
        C,
        map_yaw=0.0,
        yaw_variance=0.05**2
    )

    assert np.trace(R) > np.trace(C)

    assert np.all(
        np.linalg.eigvalsh(R) > 0
    )


def test_invalid_covariance():

    ref = simulation_reference()

    with pytest.raises(ValueError):
        ref.covariance_to_map(
            np.diag([-1.0, 1.0])
        )


def test_invalid_gps():

    ref = simulation_reference()

    with pytest.raises(ValueError):
        ref.latlon_to_world(
            float('nan'), 0.0
        )


def test_nonzero_geographic_origin():

    ref = GPSReference(
        latitude_origin=42.6682118,
        longitude_origin=-83.2184587
    )

    position = np.array([15.0, -10.0])

    lat, lon = ref.world_to_latlon(
        position
    )

    np.testing.assert_allclose(
        ref.latlon_to_world(lat, lon),
        position,
        atol=1e-7
    )

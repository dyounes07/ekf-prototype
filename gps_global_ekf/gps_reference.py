
"""Deterministic geographic reference for global localization."""

import math
import numpy as np


WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


def rotation_matrix(theta):
    """Return a 2D rotation matrix."""

    c = math.cos(theta)
    s = math.sin(theta)

    return np.array([
        [c, -s],
        [s, c]
    ])


def wrap_angle(theta):
    """Normalize an angle to [-pi, pi)."""

    return (theta + math.pi) % (2 * math.pi) - math.pi


class GPSReference:
    """Convert WGS84 GPS fixes into a fixed planar map frame."""

    def __init__(
        self,
        latitude_origin=0.0,
        longitude_origin=0.0,
        world_heading=0.0,
        map_origin_x=0.0,
        map_origin_y=0.0,
        map_origin_yaw=0.0,
        antenna_x=0.102,
        antenna_y=0.027
    ):

        values = [
            latitude_origin,
            longitude_origin,
            world_heading,
            map_origin_x,
            map_origin_y,
            map_origin_yaw,
            antenna_x,
            antenna_y
        ]

        if not np.all(np.isfinite(values)):
            raise ValueError('Invalid reference parameters')

        if not -90 < latitude_origin < 90:
            raise ValueError('Invalid latitude origin')

        if not -180 <= longitude_origin <= 180:
            raise ValueError('Invalid longitude origin')

        self.lat0 = latitude_origin
        self.lon0 = longitude_origin

        self.world_heading = world_heading

        self.map_origin = np.array([
            map_origin_x,
            map_origin_y
        ])

        self.map_yaw = map_origin_yaw

        self.antenna_offset = np.array([
            antenna_x,
            antenna_y
        ])

        self.R_world_enu = rotation_matrix(
            -world_heading
        )

        self.R_map_world = rotation_matrix(
            -map_origin_yaw
        )

        self.R_map_enu = (
            self.R_map_world @ self.R_world_enu
        )

        lat0_rad = math.radians(self.lat0)

        s = math.sin(lat0_rad)

        w = math.sqrt(
            1.0 - WGS84_E2 * s * s
        )

        self.north_radius = (
            WGS84_A * (1 - WGS84_E2) / w**3
        )

        self.east_radius = (
            WGS84_A / w * math.cos(lat0_rad)
        )

    def latlon_to_enu(self, latitude, longitude):
        """Convert geographic coordinates to local ENU."""

        if not np.all(np.isfinite([
            latitude, longitude
        ])):
            raise ValueError('Invalid GPS fix')

        if not -90 <= latitude <= 90:
            raise ValueError('Invalid latitude')

        if not -180 <= longitude <= 180:
            raise ValueError('Invalid longitude')

        dlat = math.radians(
            latitude - self.lat0
        )

        dlon_deg = (
            longitude - self.lon0 + 180
        ) % 360 - 180

        dlon = math.radians(dlon_deg)

        east = dlon * self.east_radius
        north = dlat * self.north_radius

        return np.array([east, north])

    def latlon_to_world(self, latitude, longitude):
        """Convert GPS position into world coordinates."""

        enu = self.latlon_to_enu(
            latitude, longitude
        )

        return self.R_world_enu @ enu

    def world_to_map(self, position):
        """Convert world position into map coordinates."""

        position = np.asarray(
            position, dtype=float
        )

        return self.R_map_world @ (
            position - self.map_origin
        )

    def map_to_world(self, position):
        """Convert map position into world coordinates."""

        position = np.asarray(
            position, dtype=float
        )

        return (
            self.R_map_world.T @ position
            + self.map_origin
        )

    def world_to_latlon(self, position):
        """Inverse local geographic conversion."""

        position = np.asarray(
            position, dtype=float
        )

        east, north = (
            self.R_world_enu.T @ position
        )

        latitude = self.lat0 + math.degrees(
            north / self.north_radius
        )

        longitude = self.lon0 + math.degrees(
            east / self.east_radius
        )

        longitude = (
            longitude + 180
        ) % 360 - 180

        return latitude, longitude

    def antenna_to_base(self, position, map_yaw):
        """Remove the GPS antenna's planar lever arm."""

        position = np.asarray(
            position, dtype=float
        )

        offset = (
            rotation_matrix(map_yaw)
            @ self.antenna_offset
        )

        return position - offset

    def gps_to_map(
        self,
        latitude,
        longitude,
        map_yaw
    ):
        """Convert an antenna GPS fix to base position."""

        world_position = self.latlon_to_world(
            latitude, longitude
        )

        antenna_position = self.world_to_map(
            world_position
        )

        return self.antenna_to_base(
            antenna_position,
            map_yaw
        )

    def covariance_to_map(
        self,
        covariance,
        map_yaw=None,
        yaw_variance=0.0
    ):
        """Rotate ENU covariance and include heading uncertainty.

        Assumes GPS position and heading errors are independent.
        """

        C = np.asarray(
            covariance, dtype=float
        )

        if C.shape == (3, 3):
            C = C[:2, :2]

        if C.shape != (2, 2):
            raise ValueError('Invalid GPS covariance shape')

        if not np.all(np.isfinite(C)):
            raise ValueError('Non-finite GPS covariance')

        C = 0.5 * (C + C.T)

        if np.any(np.linalg.eigvalsh(C) < 0):
            raise ValueError('Invalid GPS covariance')

        R = (
            self.R_map_enu
            @ C
            @ self.R_map_enu.T
        )

        if not math.isfinite(yaw_variance):
            raise ValueError('Invalid heading variance')

        if yaw_variance < 0:
            raise ValueError('Negative heading variance')

        if yaw_variance > 0:

            if map_yaw is None:
                raise ValueError('Heading is required')

            # Derivative of antenna correction
            # with respect to rover yaw.
            J = -rotation_matrix(map_yaw) @ np.array([
                -self.antenna_offset[1],
                self.antenna_offset[0]
            ])

            R += yaw_variance * np.outer(J, J)

        return 0.5 * (R + R.T)


def simulation_reference():
    """Reference matching the team's 2027 track spawn pose."""

    return GPSReference(
        latitude_origin=0.0,
        longitude_origin=0.0,
        world_heading=0.0,
        map_origin_x=19.02,
        map_origin_y=-5.24,
        map_origin_yaw=-math.pi / 2,
        antenna_x=0.102,
        antenna_y=0.027
    )


if __name__ == '__main__':

    ref = simulation_reference()

    # Expected antenna position at the initial rover pose.
    antenna_world = (
        ref.map_origin
        + rotation_matrix(ref.map_yaw)
        @ ref.antenna_offset
    )

    lat, lon = ref.world_to_latlon(
        antenna_world
    )

    print('SIMULATION REFERENCE')
    print('-' * 40)

    print('World origin:', ref.map_origin)
    print('World yaw:', math.degrees(ref.map_yaw))

    print('Initial antenna world:', antenna_world)

    print(f'Expected latitude:  {lat:.12f}')
    print(f'Expected longitude: {lon:.12f}')

    print(
        'Recovered base position:',
        ref.gps_to_map(lat, lon, 0.0)
    )

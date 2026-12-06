
"""Global EKF for planar rover localization.

Supports independent measurement updates from:
    - GPS position through NavSat
    - Heading measurements
    - Local velocity estimates
    - SLAM poses (future integration)

All absolute measurements must be expressed in a consistent
reference frame.

Uses sensor-specific NIS gating for outlier rejection.
Rejected measurements do not trigger automatic pose resets.

Includes SE(2) helpers for calculating map->odom transforms.
"""
import numpy as np
from ekf import PlanarEKF, wrap_angle, IX, IY, ITH, IV, IW, STATE_DIM

# chi-square 99% limits for gating, by measurement size (1, 2, 3 numbers)
# if NIS is above this, the measurement is probably an outlier
GATE = {1: 6.63, 2: 9.21, 3: 11.34}



# ---------------- SE(2) helpers: a pose is (x, y, yaw) ----------------
def se2_mul(a, b):
    # compose two 2D poses: pose b is expressed in a's frame, result is b in a's parent frame
    # (rotate b's position by a's yaw, add a's position, add the yaws)
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1],
                     a[1] + s * b[0] + c * b[1],
                     wrap_angle(a[2] + b[2])])


def se2_inv(a):
    # inverse of a pose: undoes it (a * inverse(a) = no change)
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-(c * a[0] + s * a[1]), s * a[0] - c * a[1], wrap_angle(-a[2])])


def map_to_odom(map_T_base, odom_T_base):
    """the map->odom transform. map_T_base = map_T_odom * odom_T_base, so
    map_T_odom = map_T_base * inverse(odom_T_base). corrections go here, so
    odom->base_link stays smooth (lesson 2)"""
    return se2_mul(map_T_base, se2_inv(odom_T_base))


# ---------------- gated update ----------------
def preview_nis(ekf, z, H, R, angle_rows=()):
    # compute NIS for a measurement WITHOUT applying it, so we can decide to gate it
    z, H, R = np.atleast_1d(z), np.atleast_2d(H), np.atleast_2d(R)
    e = z - H @ ekf.x
    for r in angle_rows:
        e[r] = wrap_angle(e[r])
    S = H @ ekf.P @ H.T + R
    return float(e @ np.linalg.solve(S, e))


class GlobalEKF:
    def __init__(self, x0, P0, Q):
        self.f = PlanarEKF(x0, P0, Q)

        # Separate rejection counters for each sensor
        self.rejects = {
            'gps': 0,
            'slam': 0,
            'heading': 0
        }

        # Measurement history: (kind, accepted, NIS)
        self.log = []


    def predict(self, dt):
        """Predict rover motion over dt seconds."""
        self.f.predict(dt)

    def _gated(self, kind, z, H, R, angle_rows=()):
        z = np.asarray(z, dtype=float)
        H = np.asarray(H, dtype=float)
        R = np.asarray(R, dtype=float)

        m = len(np.atleast_1d(z))

        if not np.all(np.isfinite(z)):
            self.rejects[kind] += 1
            self.log.append((kind, False, float('nan')))
            return False

        if R.shape != (m, m):
            raise ValueError("Incorrect covariance dimensions")

        if (
            not np.all(np.isfinite(R))
            or not np.allclose(R, R.T)
            or np.any(np.linalg.eigvalsh(R) <= 0)
        ):
            self.rejects[kind] += 1
            self.log.append((kind, False, float('nan')))
            return False

        try:
            nis = preview_nis(self.f, z, H, R, angle_rows)
        except np.linalg.LinAlgError:
            self.rejects[kind] += 1
            self.log.append((kind, False, float('nan')))
            return False

        if not np.isfinite(nis) or nis < 0 or nis > GATE[m]:
            self.rejects[kind] += 1
            self.log.append((kind, False, nis))
            return False

        self.f.update(z, H, R, angle_rows)

        self.rejects[kind] = 0
        self.log.append((kind, True, nis))

        return True

    def _reset_pose(self, z, H, R):
        # overwrite the measured state entries with the measurement and set their
        # covariance to R (we trust the new pose as much as the sensor says)
        z = np.atleast_1d(z)
        idx = [int(np.argmax(row)) for row in np.atleast_2d(H)]
        for zi, i in zip(z, idx):
            self.f.x[i] = zi
        self.f.x[ITH] = wrap_angle(self.f.x[ITH])
        for a, i in enumerate(idx):
            for b, j in enumerate(idx):
                self.f.P[i, j] = R[a, b]
            for k in range(STATE_DIM):
                if k not in idx:
                    self.f.P[i, k] = self.f.P[k, i] = 0.0

    def update_slam(self, x, y, yaw, R3):
        # SLAM pose in the map frame (R3 = covariance from pose_relay)
        H = np.zeros((3, STATE_DIM)); H[0, IX] = H[1, IY] = H[2, ITH] = 1
        return self._gated('slam', [x, y, yaw], H, R3, angle_rows=(2,))

    
    
    def update_gps(self, x, y, R2):
        """GPS position with a 2x2 covariance matrix."""
        R2 = np.asarray(R2, dtype=float)

        if R2.shape != (2, 2):
            raise ValueError("GPS covariance must be 2x2")

        if not np.all(np.isfinite(R2)):
            return False

        if not np.allclose(R2, R2.T):
            return False

        if np.any(np.linalg.eigvalsh(R2) <= 0):
            return False

        H = np.zeros((2, STATE_DIM))
        H[0, IX] = H[1, IY] = 1

        return self._gated('gps', [x, y], H, R2)

    def update_heading(self, yaw, variance):
        """Heading measurement in the global filter's frame."""
        if not np.isfinite(yaw):
            return False

        if not np.isfinite(variance) or variance <= 0:
            return False

        H = np.zeros((1, STATE_DIM))
        H[0, ITH] = 1

        return self._gated(
            'heading',
            [wrap_angle(yaw)],
            H,
            np.array([[variance]]),
            angle_rows=(0,)
        )

    def update_velocity(self, v, w, R2):
        """speed + turn rate from /odometry/local, so the filter knows how we are moving
        between SLAM updates"""
        H = np.zeros((2, STATE_DIM)); H[0, IV] = H[1, IW] = 1
        self.f.update([v, w], H, R2)
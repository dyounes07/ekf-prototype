"""tests for the global EKF (ekf_global.py)"""
import numpy as np
from ekf_global import GlobalEKF, se2_mul, se2_inv, map_to_odom


def test_se2_inverse():
    # a pose composed with its own inverse should be "no change" (0, 0, 0)
    a = np.array([1.0, 2.0, 0.7])
    assert np.allclose(se2_mul(a, se2_inv(a)), [0, 0, 0], atol=1e-12)


def test_map_odom_composition():
    # lesson 2 example: odom says we're at (10, 0) but in the map we're at (10.5, 0),
    # so the map->odom correction should be +0.5 in x. then check it goes both ways:
    # map_T_odom * odom_T_base should give map_T_base back
    odom_T_base = np.array([10.0, 0.0, 0.0]); map_T_base = np.array([10.5, 0.0, 0.0])
    mo = map_to_odom(map_T_base, odom_T_base)
    assert np.allclose(mo, [0.5, 0, 0])
    assert np.allclose(se2_mul(mo, odom_T_base), map_T_base)


def run(jump_at=None, jump=np.array([0.8, 0.0]), persistent=False, seed=0):
    # fake rover driving a curve with noisy SLAM poses. jump_at = which step the
    # SLAM pose jumps by `jump` meters; persistent=True means it stays shifted
    # for every later step (a real loop closure), False means just that one reading
    # (an outlier). returns the filter's error at each step and the filter itself
    rng = np.random.default_rng(seed)
    g = GlobalEKF(np.array([0, 0, 0, .5, .1]), np.diag([.1,.1,.1,.5,.5]),
                  np.diag([1e-3,1e-3,1e-3,1e-2,1e-2]))
    R3 = np.diag([.05**2, .05**2, .05**2]); dt = .1
    truth = np.array([0.0, 0.0, 0.0]); err = []
    for i in range(300):
        v, w = .5, .1
        truth = truth + [v*np.cos(truth[2])*dt, v*np.sin(truth[2])*dt, w*dt]
        g.predict(dt)
        # speed and turn rate from "/odometry/local" (noisy)
        g.update_velocity(v + rng.normal(0,.02), w + rng.normal(0,.01), np.diag([.02**2,.01**2]))
        zs = truth.copy()
        if jump_at is not None and (i == jump_at or (persistent and i > jump_at)):
            zs[:2] += jump   # shift the SLAM pose
        z = zs + rng.normal(0, .05, 3)
        g.update_slam(z[0], z[1], z[2], R3)
        err.append(np.hypot(*(g.f.x[:2] - truth[:2])))
    return np.array(err), g


def test_tracks_truth():
    # with normal SLAM noise and no jumps, the filter should stay close to truth
    err, _ = run()
    assert err[50:].mean() < 0.05


def test_single_outlier_is_rejected():
    # one bad SLAM reading should get gated out, so the estimate barely moves
    err, g = run(jump_at=150)
    assert any(not ok for _, ok, _ in g.log)
    assert err[150:170].max() < 0.15      # outlier did not drag the estimate


def test_persistent_slam_outlier_no_forced_reset():
    g = GlobalEKF(
        np.zeros(5),
        np.eye(5) * 0.01,
        np.eye(5) * 0.001
    )

    R3 = np.eye(3) * 0.01

    for _ in range(20):
        accepted = g.update_slam(20.0, 20.0, 0.0, R3)
        assert not accepted

    assert np.allclose(g.f.x[:2], [0.0, 0.0])
    assert g.rejects['slam'] == 20

    
def make_filter():
    return GlobalEKF(
        np.zeros(5),
        np.eye(5),
        np.eye(5) * 0.001
    )


def test_gps_position_update():
    g = make_filter()

    R2 = np.eye(2) * 0.01

    accepted = g.update_gps(1.0, 0.5, R2)

    assert accepted
    assert np.allclose(
        g.f.x[:2], [1.0, 0.5], atol=0.02
    )


def test_gps_outlier_rejected():
    g = make_filter()
    before = g.f.x.copy()

    accepted = g.update_gps(
        100.0, 100.0, np.eye(2) * 0.01
    )

    assert not accepted
    assert np.allclose(g.f.x, before)


def test_persistent_gps_outliers():
    g = make_filter()
    before = g.f.x.copy()

    for _ in range(20):
        assert not g.update_gps(
            100.0, 100.0, np.eye(2) * 0.01
        )

    assert np.allclose(g.f.x, before)
    assert g.rejects['gps'] == 20


def test_gps_covariance_weighting():
    g = make_filter()

    # GPS is more accurate in X than Y
    R2 = np.diag([0.01, 100.0])

    assert g.update_gps(1.0, 1.0, R2)

    assert g.f.x[0] > 0.9
    assert g.f.x[1] < 0.02


def test_invalid_gps_covariance():
    g = make_filter()
    before = g.f.x.copy()

    assert not g.update_gps(
        1.0, 1.0, np.zeros((2, 2))
    )

    assert not g.update_gps(
        1.0, 1.0, np.diag([-1.0, 1.0])
    )

    assert np.allclose(g.f.x, before)


def test_gps_recovery_after_outlier():
    g = make_filter()
    R2 = np.eye(2) * 0.01

    assert not g.update_gps(100.0, 100.0, R2)
    assert g.rejects['gps'] == 1

    assert g.update_gps(0.1, 0.1, R2)
    assert g.rejects['gps'] == 0


def test_heading_update():
    g = make_filter()

    assert g.update_heading(0.5, 0.01)
    assert abs(g.f.x[2] - 0.5) < 0.01


def test_heading_wraparound():
    g = make_filter()
    g.f.x[2] = np.pi - 0.01

    assert g.update_heading(-np.pi + 0.01, 0.01)

    assert abs(abs(g.f.x[2]) - np.pi) < 0.03


def test_independent_sensor_rejections():
    g = make_filter()

    assert not g.update_gps(
        100.0, 100.0, np.eye(2) * 0.01
    )

    assert g.rejects['gps'] == 1

    assert g.update_slam(
        0.1, 0.1, 0.0, np.eye(3) * 0.01
    )

    assert g.rejects['gps'] == 1
    assert g.rejects['slam'] == 0


def test_combined_gps_slam():
    g = make_filter()

    assert g.update_gps(
        0.5, 0.5, np.eye(2) * 0.1
    )

    assert g.update_slam(
        0.55, 0.45, 0.2, np.eye(3) * 0.01
    )

    assert np.allclose(
        g.f.x[:3], [0.55, 0.45, 0.2], atol=0.05
    )

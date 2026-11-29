"""tests for global_glue.py (the GPS version of the global filter, no ROS needed)"""
import numpy as np
from global_glue import GlobalRunner, utm_to_map, std_from_cov
from ekf_global import se2_mul


def test_utm_to_map_inverts_static_tf():
    # gps_static_transform: utm_delta = R(yaw) * map_xy. so a map point pushed
    # through that and back through utm_to_map must come out unchanged
    e0, n0, yaw = 500000.0, 4800000.0, np.radians(-90)
    mx, my = 3.0, -2.0
    c, s = np.cos(yaw), np.sin(yaw)
    e, n = e0 + c * mx - s * my, n0 + s * mx + c * my
    assert np.allclose(utm_to_map(e, n, e0, n0, yaw), [mx, my])


def test_utm_to_map_heading_north_example():
    # map x points along the rover's starting heading. if that is north (yaw=90deg),
    # then 10 m north of the datum is x=10 in the map and 10 m east is y=-10
    assert np.allclose(utm_to_map(0, 10, 0, 0, np.pi / 2), [10, 0], atol=1e-9)
    assert np.allclose(utm_to_map(10, 0, 0, 0, np.pi / 2), [0, -10], atol=1e-9)


def test_std_from_cov():
    cov = [25.0, 0, 0, 0, 25.0, 0, 0, 0, 25.0]
    assert np.isclose(std_from_cov(cov), 5.0)
    assert std_from_cov([0.0] * 9) == 5.0                 # zero cov -> default, not infinite trust
    assert std_from_cov([1e-6, 0, 0, 0, 1e-6, 0, 0, 0, 1]) == 0.5   # floor


def simulate(seed=0, T=600.0, gps_std=5.0, scale=1.05, with_gps=True, init_offset=(0.0, 0.0)):
    """rover drives a big loop at 0.4 m/s. wheel odom over-reports by `scale`
    (like the 5% we saw in the sim) so odom drifts away; gps has std gps_std.
    returns errors in the map frame (global estimate vs truth, and odom vs truth)"""
    rng = np.random.default_rng(seed)
    r = GlobalRunner(Q=np.diag([1e-3, 1e-3, 1e-4, 1e-1, 1e-1]))
    dt = 0.1
    truth = np.array([0.0, 0.0, 0.0])
    odom = np.array([0.0, 0.0, 0.0])
    v = 0.4
    g_err, o_err = [], []
    for i in range(int(T / dt)):
        t = i * dt
        w = 0.15 * np.sin(2 * np.pi * t / 120.0) + 0.02    # wiggly path, so it isn't a closed circle
        truth += [v * np.cos(truth[2]) * dt, v * np.sin(truth[2]) * dt, w * dt]
        vo, wo = v * scale, w * scale + (0.003 if scale != 1.0 else 0.0)   # 5% too far + a small gyro bias
        odom += [vo * np.cos(odom[2]) * dt, vo * np.sin(odom[2]) * dt, wo * dt]
        r.handle_odom(t, odom[0], odom[1], odom[2], vo + rng.normal(0, .02), wo + rng.normal(0, .01))
        if with_gps and i % 5 == 0:                       # 2 Hz gps
            z = truth[:2] + rng.normal(0, gps_std, 2)
            r.handle_gps(t, z[0], z[1], gps_std)
        mb = r.map_T_base
        g_err.append(np.hypot(*(mb[:2] - truth[:2])))
        o_err.append(np.hypot(*(odom[:2] - truth[:2])))
        # map->odom must always compose back to map_T_base
        assert np.allclose(se2_mul(r.map_T_odom, odom), mb, atol=1e-9)
    return np.array(g_err), np.array(o_err), r


def test_gps_stops_odom_drift():
    g_err, o_err, _ = simulate()
    # plain odometry drifts off by a lot over 10 min with a 5% scale error...
    assert o_err.max() > 15
    # ...with gps the error stays about the size of one gps fix or smaller
    assert g_err[len(g_err) // 2:].mean() < 3.0
    assert g_err[len(g_err) // 2:].max() < 6.0


def test_without_gps_it_just_follows_odom():
    g_err, o_err, _ = simulate(with_gps=False, T=120)
    assert abs(g_err[-1] - o_err[-1]) < 0.5


def test_bad_gps_fix_is_gated():
    # one fix 80 m away must be thrown out, not teleport the estimate
    rng = np.random.default_rng(1)
    r = GlobalRunner(Q=np.diag([1e-3, 1e-3, 1e-4, 1e-1, 1e-1]))
    x = 0.0
    for i in range(300):
        t = i * 0.1
        x += 0.4 * 0.1
        r.handle_odom(t, x, 0, 0, 0.4, 0.0)
        if i % 5 == 0:
            r.handle_gps(t, x + rng.normal(0, 1), rng.normal(0, 1), 1.0)
    before = r.map_T_base.copy()
    used = r.handle_gps(30.0, before[0] + 80, before[1], 1.0)
    assert used is False
    assert np.hypot(*(r.map_T_base[:2] - before[:2])) < 0.5


def test_late_messages_dropped():
    r = GlobalRunner(Q=np.diag([1e-3, 1e-3, 1e-4, 1e-1, 1e-1]))
    r.handle_odom(1.0, 0, 0, 0, 0.4, 0)
    r.handle_odom(2.0, 0.4, 0, 0, 0.4, 0)
    assert r.handle_odom(1.5, 0.2, 0, 0, 0.4, 0) is False
    assert r.handle_gps(1.2, 0, 0, 5.0) is False
    assert r.dropped == 2
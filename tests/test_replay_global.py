"""tests for replay_global.py (the parts that don't need a bag or ros)"""
import numpy as np

from replay_global import run_global, jitter, report


def make_events(seed=0, secs=300, odom_scale=1.15, gps_std=3.0):
    # true path is a slow wiggly line that mostly goes forward. odom reads 15% too far (drifts), gps is noisy but unbiased
    rng = np.random.default_rng(seed)
    ev, truth = [], []
    x = y = yaw = 0.0
    ox = oy = 0.0
    v, w = 0.5, 0.0
    for k in range(int(secs * 10)):
        t = k * 0.1
        w = 0.05 * np.sin(t / 15.0)
        yaw += w * 0.1
        x += v * np.cos(yaw) * 0.1
        y += v * np.sin(yaw) * 0.1
        ox += odom_scale * v * np.cos(yaw) * 0.1
        oy += odom_scale * v * np.sin(yaw) * 0.1
        ev.append((t, 'odom', (ox, oy, yaw, odom_scale * v, w)))
        truth.append((x, y))
        if k % 5 == 0:
            ev.append((t, 'gps', (x + rng.normal(0, gps_std), y + rng.normal(0, gps_std), gps_std)))
    return ev, np.array(truth)


def test_run_global_beats_odom_alone():
    ev, truth = make_events()
    res = run_global(ev)
    n = len(res['t'])
    err_f = np.hypot(*(res['state'][:, :2] - truth[:n]).T)
    err_o = np.hypot(*(res['odom_xy'] - truth[:n]).T)
    half = n // 2
    assert err_o[half:].mean() > 8           # odom drifted a lot
    assert err_f[half:].mean() < 5.0         # gps pulled it back
    assert res['gps_used'].sum() > 0.9 * len(res['gps_used'])
    assert res['map_T_odom'].shape == (n, 3)


def test_jitter_is_smaller_for_the_filter():
    ev, _ = make_events()
    res = run_global(ev)
    assert jitter(res['state'][:, :2]) < jitter(res['gps_xy'])


def test_report_runs(capsys):
    ev, _ = make_events(secs=120)
    report(run_global(ev))
    out = capsys.readouterr().out
    assert 'rms distance to the gps fixes' in out
    assert 'gated out' in out

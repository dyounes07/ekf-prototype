
"""Offline GPS and IMU heading covariance tuning."""

import sys
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

from ekf_global import GlobalEKF

from evaluate_global import (
    read_bag,
    prepare_timestamps,
    align_ground_truth,
    interpolate_pose,
    pose_values,
    stamp_seconds,
    wrap_angle
)


# ---------------- Configuration ----------------

Q = np.diag([
    0.01,
    0.01,
    0.005,
    0.05,
    0.01
])

GPS_SCALES = [
    0.01,
    0.004,
    0.001
]

HEADING_STDS = [
    None,
    0.02,
    0.05,
    0.10,
    0.20
]

VELOCITY_VARIANCE_FLOOR = 0.01
ANGULAR_VARIANCE_FLOOR = 0.0001

HEADING_INTERVAL = 0.1


# ---------------- Read recorded measurements ----------------

def load_events(path):
    events = []
    initial = None

    typestore = get_typestore(Stores.ROS2_HUMBLE)

    with AnyReader(
        [Path(path)],
        default_typestore=typestore
    ) as reader:

        connections = [
            c for c in reader.connections
            if c.topic in (
                '/odometry/local',
                '/odometry/gps_test',
                '/odometry/global_custom',
                '/imu/data'
            )
        ]

        for connection, _, raw in reader.messages(
            connections=connections
        ):
            msg = reader.deserialize(
                raw, connection.msgtype
            )

            t = stamp_seconds(msg.header.stamp)

            if t <= 0:
                continue

            topic = connection.topic

            # IMU orientation measurement.
            if topic == '/imu/data':
                q = msg.orientation

                if msg.orientation_covariance[0] == -1:
                    continue

                quat = np.array([
                    q.x, q.y, q.z, q.w
                ])

                if not np.all(np.isfinite(quat)):
                    continue

                if np.linalg.norm(quat) < 1e-8:
                    continue

                quat /= np.linalg.norm(quat)

                x, y, z, w = quat

                yaw = np.arctan2(
                    2 * (w*z + x*y),
                    1 - 2 * (y*y + z*z)
                )

                events.append((
                    t,
                    'heading',
                    np.array([yaw]),
                    None
                ))

                continue

            # All remaining topics must use the odom frame.
            if msg.header.frame_id != 'odom':
                raise ValueError(
                    f'Unexpected frame: {msg.header.frame_id}'
                )

            # Initialize from the recorded custom EKF state.
            if topic == '/odometry/global_custom':

                if initial is None:
                    position, _, yaw = pose_values(
                        msg.pose.pose
                    )

                    twist = msg.twist.twist

                    x0 = np.array([
                        position[0],
                        position[1],
                        yaw,
                        twist.linear.x,
                        twist.angular.z
                    ])

                    pc = np.asarray(
                        msg.pose.covariance
                    ).reshape(6, 6)

                    tc = np.asarray(
                        msg.twist.covariance
                    ).reshape(6, 6)

                    P0 = np.zeros((5, 5))

                    P0[:3, :3] = pc[
                        np.ix_(
                            [0, 1, 5],
                            [0, 1, 5]
                        )
                    ]

                    P0[3:, 3:] = tc[
                        np.ix_(
                            [0, 5],
                            [0, 5]
                        )
                    ]

                    initial = (t, x0, P0)

            # Local velocity measurements.
            elif topic == '/odometry/local':

                twist = msg.twist.twist

                z = np.array([
                    twist.linear.x,
                    twist.angular.z
                ])

                C = np.asarray(
                    msg.twist.covariance
                ).reshape(6, 6)

                R = C[
                    np.ix_([0, 5], [0, 5])
                ].copy()

                R = 0.5 * (R + R.T)

                R[0, 0] = max(
                    R[0, 0],
                    VELOCITY_VARIANCE_FLOOR
                )

                R[1, 1] = max(
                    R[1, 1],
                    ANGULAR_VARIANCE_FLOOR
                )

                events.append((
                    t,
                    'velocity',
                    z,
                    R
                ))

            # NavSat GPS position measurements.
            elif topic == '/odometry/gps_test':

                p = msg.pose.pose.position

                z = np.array([p.x, p.y])

                C = np.asarray(
                    msg.pose.covariance
                ).reshape(6, 6)

                R = C[:2, :2].copy()
                R = 0.5 * (R + R.T)

                events.append((
                    t,
                    'gps',
                    z,
                    R
                ))

    if initial is None:
        raise ValueError(
            'No recorded custom EKF state'
        )

    events.sort(key=lambda event: event[0])

    return initial, events


# ---------------- Replay the global EKF ----------------

def replay(initial, events, gps_scale, heading_std=None):

    t0, x0, P0 = initial

    g = GlobalEKF(x0, P0, Q)

    last_time = t0

    output = [
        [t0, *x0[:3]]
    ]

    gps_accepted = 0
    gps_rejected = 0

    heading_accepted = 0
    heading_rejected = 0

    last_heading_time = -np.inf

    for t, kind, z, R in events:

        if t <= t0:
            continue

        if not np.all(np.isfinite(z)):
            continue

        # Validate measurements.
        if kind == 'heading':

            if heading_std is None:
                continue

            # Limit heading updates to approximately 10 Hz.
            if t - last_heading_time < HEADING_INTERVAL:
                continue

            last_heading_time = t

        else:

            if not np.all(np.isfinite(R)):
                continue

            if np.any(np.linalg.eigvalsh(R) <= 0):
                continue

        # Predict the filter to the measurement timestamp.
        dt = t - last_time

        if dt < 0:
            continue

        while dt > 0:
            step = min(dt, 0.05)

            g.predict(step)

            dt -= step

        last_time = t

        # Fuse velocity.
        if kind == 'velocity':

            g.update_velocity(
                z[0],
                z[1],
                R
            )

        # Fuse IMU heading.
        elif kind == 'heading':

            accepted = g.update_heading(
                z[0],
                heading_std**2
            )

            if accepted:
                heading_accepted += 1
            else:
                heading_rejected += 1

        # Fuse GPS position.
        elif kind == 'gps':

            accepted = g.update_gps(
                z[0],
                z[1],
                R * gps_scale
            )

            if accepted:
                gps_accepted += 1
            else:
                gps_rejected += 1

        output.append([
            t,
            *g.f.x[:3]
        ])

    return (
        np.asarray(output),
        gps_accepted,
        gps_rejected,
        heading_accepted,
        heading_rejected
    )


# ---------------- Evaluate accuracy ----------------

def score(times, estimate, truth):

    est = interpolate_pose(
        times, estimate
    )

    ref = interpolate_pose(
        times, truth
    )

    position_error = np.linalg.norm(
        est[:, :2] - ref[:, :2],
        axis=1
    )

    yaw_error = wrap_angle(
        est[:, 2] - ref[:, 2]
    )

    position_rmse = np.sqrt(
        np.mean(position_error**2)
    )

    maximum_error = np.max(
        position_error
    )

    heading_rmse = np.degrees(
        np.sqrt(
            np.mean(yaw_error**2)
        )
    )

    return (
        position_rmse,
        maximum_error,
        heading_rmse
    )


# ---------------- Run tuning experiments ----------------

def main(path):

    print('Reading recorded ROS bag...')

    data = prepare_timestamps(
        read_bag(path)
    )

    truth = align_ground_truth(
        data['truth']
    )

    initial, events = load_events(path)

    print(f'Loaded {len(events)} measurement events.')

    for kind in ('velocity', 'gps', 'heading'):
        count = sum(
            event[1] == kind
            for event in events
        )

        print(f'{kind}: {count}')

    runs = []

    # Test all GPS and heading covariance combinations.
    for scale in GPS_SCALES:

        for heading_std in HEADING_STDS:

            label = (
                'disabled'
                if heading_std is None
                else f'{heading_std:.2f} rad'
            )

            print(
                f'Testing GPS scale={scale}, '
                f'heading={label}'
            )

            result = replay(
                initial,
                events,
                scale,
                heading_std
            )

            runs.append((
                scale,
                heading_std,
                *result
            ))

    # Use the same comparison interval for every run.
    start = max(
        initial[0],
        truth[0, 0],
        data['local'][0, 0],
        data['custom'][0, 0],
        data['gps'][0, 0]
    )

    end = min(
        truth[-1, 0],
        data['local'][-1, 0],
        data['custom'][-1, 0],
        data['gps'][-1, 0],
        *(r[2][-1, 0] for r in runs)
    )

    if end <= start:
        raise ValueError(
            'No overlapping time interval'
        )

    times = np.arange(
        start, end, 0.2
    )

    print('\nEVALUATION INFORMATION')
    print(f'Duration: {end-start:.2f} seconds')
    print(f'Samples: {len(times)}')

    # Original recorded performance.
    print('\nBASELINE COMPARISON')
    print('-' * 65)

    for name in ('local', 'custom', 'gps'):

        rmse, maximum, heading = score(
            times,
            data[name],
            truth
        )

        heading_label = (
            'N/A'
            if name == 'gps'
            else f'{heading:.3f} deg'
        )

        print(
            f'{name:10s} '
            f'RMSE={rmse:.4f} m  '
            f'Max={maximum:.4f} m  '
            f'Yaw={heading_label}'
        )

    # Results from all tuning experiments.
    print('\nGPS + HEADING COVARIANCE TUNING')
    print('-' * 110)

    print(
        f"{'GPS scale':>10} "
        f"{'Heading std':>12} "
        f"{'RMSE':>10} "
        f"{'Max':>10} "
        f"{'Yaw RMSE':>10} "
        f"{'GPS acc':>8} "
        f"{'GPS rej':>8} "
        f"{'Yaw acc':>8} "
        f"{'Yaw rej':>8}"
    )

    results = []

    for run in runs:

        (
            scale,
            heading_std,
            trajectory,
            ga,
            gr,
            ha,
            hr
        ) = run

        rmse, maximum, heading = score(
            times,
            trajectory,
            truth
        )

        heading_label = (
            'disabled'
            if heading_std is None
            else f'{heading_std:.2f} rad'
        )

        print(
            f'{scale:10.4f} '
            f'{heading_label:>12} '
            f'{rmse:9.4f}m '
            f'{maximum:9.4f}m '
            f'{heading:9.3f}d '
            f'{ga:8d} '
            f'{gr:8d} '
            f'{ha:8d} '
            f'{hr:8d}'
        )

        results.append({
            'scale': scale,
            'heading_std': heading_std,
            'rmse': rmse,
            'max_error': maximum,
            'heading_rmse': heading,
            'gps_accepted': ga,
            'gps_rejected': gr,
            'heading_accepted': ha,
            'heading_rejected': hr
        })

    # Identify best position configuration.
    best_position = min(
        results,
        key=lambda r: r['rmse']
    )

    # Identify best heading configuration.
    best_heading = min(
        results,
        key=lambda r: r['heading_rmse']
    )

    # Identify lowest maximum position error.
    best_maximum = min(
        results,
        key=lambda r: r['max_error']
    )

    print('\nBEST POSITION RMSE')
    print('-' * 50)
    print(f"GPS scale: {best_position['scale']}")
    print(f"Heading std: {best_position['heading_std']}")
    print(f"Position RMSE: {best_position['rmse']:.4f} m")
    print(f"Max error: {best_position['max_error']:.4f} m")
    print(f"Heading RMSE: {best_position['heading_rmse']:.3f} deg")

    print('\nBEST HEADING RMSE')
    print('-' * 50)
    print(f"GPS scale: {best_heading['scale']}")
    print(f"Heading std: {best_heading['heading_std']}")
    print(f"Position RMSE: {best_heading['rmse']:.4f} m")
    print(f"Max error: {best_heading['max_error']:.4f} m")
    print(f"Heading RMSE: {best_heading['heading_rmse']:.3f} deg")

    print('\nLOWEST MAXIMUM POSITION ERROR')
    print('-' * 50)
    print(f"GPS scale: {best_maximum['scale']}")
    print(f"Heading std: {best_maximum['heading_std']}")
    print(f"Position RMSE: {best_maximum['rmse']:.4f} m")
    print(f"Max error: {best_maximum['max_error']:.4f} m")
    print(f"Heading RMSE: {best_maximum['heading_rmse']:.3f} deg")


if __name__ == '__main__':

    if len(sys.argv) != 2:
        print('Usage: python tune_global.py <bag_path>')
        sys.exit(1)

    main(sys.argv[1])

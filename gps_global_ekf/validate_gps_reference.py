
"""Validate deterministic GPS conversion against recorded ROS data."""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

from gps_reference import simulation_reference

from evaluate_global import (
    read_bag,
    prepare_timestamps,
    align_ground_truth,
    interpolate_pose,
    stamp_seconds
)


def quaternion_to_yaw(q):

    quat = np.array([q.x, q.y, q.z, q.w])

    if not np.all(np.isfinite(quat)):
        return np.nan

    norm = np.linalg.norm(quat)

    if norm < 1e-8:
        return np.nan

    x, y, z, w = quat / norm

    return np.arctan2(
        2.0 * (w*z + x*y),
        1.0 - 2.0 * (y*y + z*z)
    )


def load_raw_measurements(path):

    gps = []
    heading = []

    typestore = get_typestore(Stores.ROS2_HUMBLE)

    with AnyReader(
        [Path(path)],
        default_typestore=typestore
    ) as reader:

        connections = [
            c for c in reader.connections
            if c.topic in [
                '/gps/fix_cov',
                '/imu/data'
            ]
        ]

        for connection, timestamp, raw in reader.messages(
            connections=connections
        ):

            msg = reader.deserialize(
                raw,
                connection.msgtype
            )

            t = (
                msg.header.stamp.sec
                + msg.header.stamp.nanosec * 1e-9
            )

            if t <= 0:
                continue

            if connection.topic == '/gps/fix_cov':

                if msg.status.status < 0:
                    continue

                if not np.all(np.isfinite([
                    msg.latitude,
                    msg.longitude
                ])):
                    continue

                gps.append([
                    t,
                    msg.latitude,
                    msg.longitude
                ])

            elif connection.topic == '/imu/data':

                if msg.orientation_covariance[0] == -1:
                    continue

                yaw = quaternion_to_yaw(
                    msg.orientation
                )

                if np.isfinite(yaw):
                    heading.append([t, yaw])

    if not gps or not heading:
        raise ValueError('Missing GPS or IMU data')

    gps = np.asarray(gps, dtype=float)
    heading = np.asarray(heading, dtype=float)

    gps = gps[np.argsort(gps[:, 0])]
    heading = heading[np.argsort(heading[:, 0])]

    _, indices = np.unique(
        heading[:, 0],
        return_index=True
    )

    heading = heading[indices]

    return gps, heading


def convert_gps(gps, heading):

    ref = simulation_reference()

    # Avoid extrapolating heading outside recorded data.
    valid = (
        (gps[:, 0] >= heading[0, 0])
        & (gps[:, 0] <= heading[-1, 0])
    )

    gps = gps[valid]

    yaw = np.interp(
        gps[:, 0],
        heading[:, 0],
        np.unwrap(heading[:, 1])
    )

    corrected = []
    uncorrected = []

    for row, theta in zip(gps, yaw):

        t, lat, lon = row

        antenna_world = ref.latlon_to_world(
            lat, lon
        )

        antenna_map = ref.world_to_map(
            antenna_world
        )

        base_map = ref.gps_to_map(
            lat, lon, theta
        )

        corrected.append([
            t, *base_map, theta
        ])

        uncorrected.append([
            t, *antenna_map, theta
        ])

    if not corrected:
        raise ValueError('No overlapping GPS and IMU data')

    return (
        np.asarray(corrected),
        np.asarray(uncorrected)
    )


def calculate_metrics(estimate, truth):

    residual = estimate[:, :2] - truth[:, :2]

    error = np.linalg.norm(
        residual, axis=1
    )

    return {
        'rmse': np.sqrt(np.mean(error**2)),
        'mean': np.mean(error),
        'max': np.max(error),
        'bias_x': np.mean(residual[:, 0]),
        'bias_y': np.mean(residual[:, 1]),
        'errors': error
    }


def main(path):

    path = Path(path)

    print(f'\nReading {path.name}...')

    data = prepare_timestamps(
        read_bag(path)
    )

    truth = align_ground_truth(
        data['truth']
    )

    gps, heading = load_raw_measurements(path)

    print(f'Raw GPS measurements: {len(gps)}')
    print(f'IMU measurements: {len(heading)}')

    corrected, uncorrected = convert_gps(
        gps, heading
    )

    trajectories = {
        'Local EKF': data['local'],
        'Original NavSat': data['gps'],
        'Original custom EKF': data['custom'],
        'Deterministic GPS (antenna)': uncorrected,
        'Deterministic GPS (base)': corrected
    }

    start = max(
        truth[0, 0],
        *(a[0, 0] for a in trajectories.values())
    )

    end = min(
        truth[-1, 0],
        *(a[-1, 0] for a in trajectories.values())
    )

    if end <= start:
        raise ValueError('No overlapping data')

    times = np.arange(start, end, 0.2)

    elapsed = times - start

    truth_interp = interpolate_pose(
        times, truth
    )

    metrics = {}
    estimates = {}

    print('\nVALIDATION RESULTS')
    print('-' * 100)

    print(
        f"{'Source':32s}"
        f"{'RMSE':>10}"
        f"{'Max':>10}"
        f"{'X bias':>12}"
        f"{'Y bias':>12}"
    )

    for name, trajectory in trajectories.items():

        estimate = interpolate_pose(
            times, trajectory
        )

        estimates[name] = estimate

        m = calculate_metrics(
            estimate,
            truth_interp
        )

        metrics[name] = m

        print(
            f'{name:32s}'
            f"{m['rmse']:9.4f}m"
            f"{m['max']:9.4f}m"
            f"{m['bias_x']:11.4f}m"
            f"{m['bias_y']:11.4f}m"
        )

    output = Path(
        'results/gps_reference'
    ) / path.name

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Compare position errors.

    plt.figure(figsize=(12, 6))

    for name, m in metrics.items():

        plt.plot(
            elapsed,
            m['errors'],
            label=name
        )

    plt.xlabel('Elapsed time (s)')
    plt.ylabel('Position error (m)')
    plt.title('Deterministic GPS validation')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output / 'position_errors.png',
        dpi=180
    )

    plt.close()

    # Compare trajectories.

    plt.figure(figsize=(9, 7))

    plt.plot(
        truth_interp[:, 0],
        truth_interp[:, 1],
        color='black',
        linewidth=2,
        label='Ground truth'
    )

    for name, estimate in estimates.items():

        plt.plot(
            estimate[:, 0],
            estimate[:, 1],
            label=name,
            alpha=0.8
        )

    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title('Trajectory comparison')
    plt.axis('equal')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output / 'trajectory.png',
        dpi=180
    )

    plt.close()

    # Examine systematic coordinate errors.

    for axis, label in enumerate(['X', 'Y']):

        plt.figure(figsize=(12, 5))

        for name, estimate in estimates.items():

            residual = (
                estimate[:, axis]
                - truth_interp[:, axis]
            )

            plt.plot(
                elapsed,
                residual,
                label=name
            )

        plt.axhline(
            0.0,
            color='black',
            linestyle='--'
        )

        plt.xlabel('Elapsed time (s)')
        plt.ylabel(f'{label} residual (m)')
        plt.title(f'{label}-coordinate bias')
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            output / f'bias_{label.lower()}.png',
            dpi=180
        )

        plt.close()

    old_rmse = metrics['Original NavSat']['rmse']

    new_rmse = metrics[
        'Deterministic GPS (base)'
    ]['rmse']

    print('\nGPS CONVERSION COMPARISON')

    print(f'Original RMSE: {old_rmse:.4f} m')
    print(f'New RMSE:      {new_rmse:.4f} m')

    if old_rmse > 0:

        improvement = (
            1 - new_rmse / old_rmse
        ) * 100

        print(
            f'RMSE improvement: {improvement:.2f}%'
        )

    print(f'\nResults saved to {output}')


if __name__ == '__main__':

    if len(sys.argv) < 2:

        print(
            'Usage: python validate_gps_reference.py '
            '<bag_path> [additional_bag_paths]'
        )

        sys.exit(1)

    for bag in sys.argv[1:]:
        main(bag)

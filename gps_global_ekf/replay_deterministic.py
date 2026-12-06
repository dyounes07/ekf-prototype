
"""Replay the global EKF using deterministic GPS measurements."""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from gps_reference import simulation_reference

from tune_global import load_events, replay

from validate_gps_reference import (
    load_raw_measurements,
    calculate_metrics
)

from evaluate_global import (
    read_bag,
    prepare_timestamps,
    align_ground_truth,
    interpolate_pose,
    wrap_angle
)


GPS_SCALE = 0.001
HEADING_STD = 0.05
MAX_HEADING_AGE = 0.1


def create_gps_events(gps, heading):

    ref = simulation_reference()

    events = []
    trajectory = []
    skipped = 0

    for t, lat, lon in gps:

        # Use the most recent available IMU heading.
        # Do not use future measurements.
        index = np.searchsorted(
            heading[:, 0], t, side='right'
        ) - 1

        if index < 0:
            skipped += 1
            continue

        heading_time, yaw = heading[index]

        if t - heading_time > MAX_HEADING_AGE:
            skipped += 1
            continue

        position = ref.gps_to_map(
            lat, lon, yaw
        )

        # Simulation-specific covariance from GPS relay.
        # replay() applies GPS_SCALE afterward.
        R = ref.covariance_to_map(
            np.eye(2) * 25.0
        )

        events.append((
            t, 'gps', position, R
        ))

        trajectory.append([
            t, *position, yaw
        ])

    if not events:
        raise ValueError('No valid GPS events')

    print(f'Deterministic GPS events: {len(events)}')
    print(f'Skipped GPS events: {skipped}')

    return events, np.asarray(trajectory)


def heading_rmse(estimate, truth):

    residual = wrap_angle(
        estimate[:, 2] - truth[:, 2]
    )

    return np.degrees(
        np.sqrt(np.mean(residual**2))
    )


def main(path):

    path = Path(path)

    print(f'\nReading {path.name}...')

    data = prepare_timestamps(
        read_bag(path)
    )

    truth = align_ground_truth(
        data['truth']
    )

    initial, original_events = load_events(path)

    gps, heading = load_raw_measurements(path)

    new_gps_events, gps_trajectory = (
        create_gps_events(gps, heading)
    )

    # Replace only the original GPS events.
    # Preserve local velocity and IMU measurements.
    deterministic_events = [
        event for event in original_events
        if event[1] != 'gps'
    ]

    deterministic_events.extend(new_gps_events)

    deterministic_events.sort(
        key=lambda event: event[0]
    )

    # Use identical initial states and covariance for
    # both replays to isolate the GPS conversion change.
    print('Replaying tuned NavSat EKF...')

    old_result = replay(
        initial,
        original_events,
        GPS_SCALE,
        HEADING_STD
    )

    print('Replaying deterministic GPS EKF...')

    new_result = replay(
        initial,
        deterministic_events,
        GPS_SCALE,
        HEADING_STD
    )

    old_trajectory = old_result[0]

    new_trajectory, ga, gr, ha, hr = new_result

    trajectories = {
        'Local EKF': data['local'],
        'Recorded custom EKF': data['custom'],
        'Tuned NavSat EKF': old_trajectory,
        'Deterministic GPS': gps_trajectory,
        'Deterministic GPS EKF': new_trajectory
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

    print('\nDETERMINISTIC EKF RESULTS')
    print('-' * 100)

    print(
        f"{'Source':30s}"
        f"{'RMSE':>10}"
        f"{'Max':>10}"
        f"{'Yaw RMSE':>12}"
        f"{'X bias':>12}"
        f"{'Y bias':>12}"
    )

    for name, trajectory in trajectories.items():

        estimate = interpolate_pose(
            times, trajectory
        )

        estimates[name] = estimate

        m = calculate_metrics(
            estimate, truth_interp
        )

        yaw_error = heading_rmse(
            estimate, truth_interp
        )

        metrics[name] = m

        yaw_text = (
            'N/A'
            if name == 'Deterministic GPS'
            else f'{yaw_error:.3f}d'
        )

        print(
            f'{name:30s}'
            f"{m['rmse']:9.4f}m"
            f"{m['max']:9.4f}m"
            f"{yaw_text:>12}"
            f"{m['bias_x']:11.4f}m"
            f"{m['bias_y']:11.4f}m"
        )

    print('\nMEASUREMENT ACCEPTANCE')

    print(f'GPS accepted: {ga}')
    print(f'GPS rejected: {gr}')
    print(f'Heading accepted: {ha}')
    print(f'Heading rejected: {hr}')

    output = (
        Path('results/deterministic_ekf')
        / path.name
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Position error comparison.
    plt.figure(figsize=(12, 6))

    for name, m in metrics.items():

        plt.plot(
            elapsed,
            m['errors'],
            label=name
        )

    plt.xlabel('Elapsed time (s)')
    plt.ylabel('Position error (m)')
    plt.title('Deterministic GPS EKF validation')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output / 'position_errors.png',
        dpi=180
    )

    plt.close()

    # Trajectory comparison.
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
            label=name
        )

    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title('Deterministic EKF trajectory')
    plt.axis('equal')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output / 'trajectory.png',
        dpi=180
    )

    plt.close()

    # Coordinate residuals.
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
        plt.title(f'{label}-coordinate error')
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            output / f'bias_{label.lower()}.png',
            dpi=180
        )

        plt.close()

    # Save numerical results.
    np.savez(
        output / 'evaluation.npz',
        times=times,
        truth=truth_interp,
        local=estimates['Local EKF'],
        recorded=estimates['Recorded custom EKF'],
        navsat_ekf=estimates['Tuned NavSat EKF'],
        deterministic_gps=estimates[
            'Deterministic GPS'
        ],
        deterministic_ekf=estimates[
            'Deterministic GPS EKF'
        ]
    )

    old_rmse = metrics[
        'Tuned NavSat EKF'
    ]['rmse']

    new_rmse = metrics[
        'Deterministic GPS EKF'
    ]['rmse']

    print('\nFINAL COMPARISON')
    print(f'Tuned NavSat RMSE:    {old_rmse:.4f} m')
    print(f'Deterministic RMSE:   {new_rmse:.4f} m')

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
            'Usage: python replay_deterministic.py '
            '<bag_path> [additional_bag_paths]'
        )

        sys.exit(1)

    for bag in sys.argv[1:]:
        main(bag)


"""Offline robustness tests for the GPS-based global EKF."""

import sys
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from tune_global import load_events, replay

from evaluate_global import (
    read_bag,
    prepare_timestamps,
    align_ground_truth,
    interpolate_pose,
    wrap_angle
)


GPS_SCALE = 0.001
HEADING_STD = 0.05


def modify_events(events, start, mode, window=None):
    """Simulate missing or faulty GPS measurements."""

    modified = []
    affected = 0

    for t, kind, z, R in events:

        elapsed = t - start

        if kind != 'gps':
            modified.append((t, kind, z, R))
            continue

        if mode == 'normal':
            modified.append((t, kind, z, R))
            continue

        if mode == 'no_gps':
            affected += 1
            continue

        inside = window[0] <= elapsed < window[1]

        if inside and mode == 'outage':
            affected += 1
            continue

        if inside and mode == 'outlier':
            # Simulate a large erroneous GPS position.
            z = z.copy()
            z += np.array([20.0, -20.0])
            affected += 1

        modified.append((t, kind, z, R))

    return modified, affected


def calculate_errors(times, estimate, truth):

    est = interpolate_pose(times, estimate)
    ref = interpolate_pose(times, truth)

    position_error = np.linalg.norm(
        est[:, :2] - ref[:, :2],
        axis=1
    )

    heading_error = np.degrees(
        wrap_angle(est[:, 2] - ref[:, 2])
    )

    return position_error, heading_error


def main(path):

    data = prepare_timestamps(read_bag(path))
    truth = align_ground_truth(data['truth'])

    initial, events = load_events(path)

    start = max(
        initial[0],
        truth[0, 0],
        data['local'][0, 0],
        data['custom'][0, 0],
        data['gps'][0, 0]
    )

    scenarios = [
        ('Normal GPS', 'normal', None),
        ('No GPS', 'no_gps', None),
        ('Straight-line outage', 'outage', (25, 35)),
        ('Rotation outage', 'outage', (55, 65)),
        ('Curved-motion outage', 'outage', (75, 90)),
        ('30-second outage', 'outage', (55, 85)),
        ('Single GPS outlier', 'outlier', (30, 30.2)),
        ('Persistent GPS outliers', 'outlier', (55, 65))
    ]

    runs = []

    for name, mode, window in scenarios:

        print(f'Running: {name}')

        modified, affected = modify_events(
            events,
            start,
            mode,
            window
        )

        result = replay(
            initial,
            modified,
            GPS_SCALE,
            HEADING_STD
        )

        runs.append((
            name, mode, window,
            affected, *result
        ))

    end = min(
        truth[-1, 0],
        data['local'][-1, 0],
        *(r[4][-1, 0] for r in runs)
    )

    times = np.arange(start, end, 0.2)
    elapsed = times - start

    results = []
    error_curves = {}

    print('\nROBUSTNESS TEST RESULTS')
    print('-' * 110)

    print(
        f"{'Scenario':28s} "
        f"{'RMSE':>9} "
        f"{'Max':>9} "
        f"{'Yaw RMSE':>10} "
        f"{'Affected':>9} "
        f"{'GPS rej':>9} "
        f"{'Yaw rej':>9}"
    )

    for run in runs:

        (
            name, mode, window, affected,
            trajectory, ga, gr, ha, hr
        ) = run

        pe, he = calculate_errors(
            times, trajectory, truth
        )

        rmse = np.sqrt(np.mean(pe**2))
        maximum = np.max(pe)
        yaw_rmse = np.sqrt(np.mean(he**2))

        error_curves[name] = pe

        print(
            f'{name:28s} '
            f'{rmse:8.4f}m '
            f'{maximum:8.4f}m '
            f'{yaw_rmse:9.3f}d '
            f'{affected:9d} '
            f'{gr:9d} '
            f'{hr:9d}'
        )

        row = {
            'scenario': name,
            'position_rmse_m': rmse,
            'maximum_error_m': maximum,
            'heading_rmse_deg': yaw_rmse,
            'affected_gps': affected,
            'gps_accepted': ga,
            'gps_rejected': gr,
            'heading_accepted': ha,
            'heading_rejected': hr
        }

        if window is not None:

            during = (
                (elapsed >= window[0])
                & (elapsed < window[1])
            )

            recovery = (
                (elapsed >= window[1])
                & (elapsed < window[1] + 10)
            )

            if np.any(during):
                row['failure_window_rmse_m'] = float(
                    np.sqrt(np.mean(pe[during]**2))
                )

            if np.any(recovery):
                row['recovery_rmse_m'] = float(
                    np.sqrt(np.mean(pe[recovery]**2))
                )

            print(
                '  Failure-window RMSE: '
                f"{row.get('failure_window_rmse_m', np.nan):.4f} m"
            )

            print(
                '  First 10s after recovery RMSE: '
                f"{row.get('recovery_rmse_m', np.nan):.4f} m"
            )

        if mode == 'outlier':
            passed = affected > 0 and gr >= affected

            print(
                '  Outlier rejection check: '
                + ('PASS' if passed else 'CHECK')
            )

        results.append(row)

    output = Path('results/stress_tests')
    output.mkdir(parents=True, exist_ok=True)

    fields = [
        'scenario',
        'position_rmse_m',
        'maximum_error_m',
        'heading_rmse_deg',
        'affected_gps',
        'gps_accepted',
        'gps_rejected',
        'heading_accepted',
        'heading_rejected',
        'failure_window_rmse_m',
        'recovery_rmse_m'
    ]

    with open(output / 'stress_results.csv', 'w') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    # Compare outage behavior.
    plt.figure(figsize=(12, 6))

    for name, error in error_curves.items():

        if 'outlier' not in name.lower():
            plt.plot(elapsed, error, label=name)

    plt.xlabel('Elapsed time (s)')
    plt.ylabel('Position error (m)')
    plt.title('GPS outage robustness')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / 'gps_outages.png', dpi=180)
    plt.close()

    # Compare injected GPS outliers.
    plt.figure(figsize=(12, 6))

    for name, error in error_curves.items():

        if name == 'Normal GPS' or 'outlier' in name.lower():
            plt.plot(elapsed, error, label=name)

    plt.xlabel('Elapsed time (s)')
    plt.ylabel('Position error (m)')
    plt.title('GPS outlier rejection')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / 'gps_outliers.png', dpi=180)
    plt.close()

    print(f'\nResults saved to {output}')


if __name__ == '__main__':

    if len(sys.argv) != 2:
        print('Usage: python stress_test_global.py <bag_path>')
        sys.exit(1)

    main(sys.argv[1])

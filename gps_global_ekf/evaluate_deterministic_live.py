
"""Offline evaluation of GPS-based global EKF localization."""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


TOPICS = {
    '/odometry/local': 'local',
    '/odometry/global_custom': 'custom',
    '/odometry/gps_deterministic': 'gps',
    '/gazebo_world/ground_truth': 'truth',
    '/clock': 'clock'
}

# Measured base_link -> chassis_link translation.
CHASSIS_OFFSET = np.array([0.257, 0.0, 0.130])

# Initial Gazebo chassis pose, recorded before movement.
INITIAL_POSITION = np.array([
    19.019999038878726,
    -5.498870036097882,
    0.1250044965656807
])

INITIAL_QUAT = np.array([
    0.0070096764,
    0.0070097025,
    -0.70707319,
    0.70707088
])


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rotation_matrix(q):
    """Convert quaternion (x,y,z,w) to a rotation matrix."""
    q = np.asarray(q, dtype=float)
    x, y, z, w = q / np.linalg.norm(q)

    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ])


def pose_values(pose):
    p = pose.position
    q = pose.orientation

    position = np.array([p.x, p.y, p.z])
    rotation = rotation_matrix([q.x, q.y, q.z, q.w])

    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])

    return position, rotation, yaw


def read_bag(path):
    """Extract all localization estimates and simulation time."""
    data = {name: [] for name in TOPICS.values()}
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    with AnyReader(
        [Path(path)],
        default_typestore=typestore
    ) as reader:

        connections = [
            c for c in reader.connections
            if c.topic in TOPICS
        ]

        for connection, timestamp, raw in reader.messages(
            connections=connections
        ):
            msg = reader.deserialize(raw, connection.msgtype)
            kind = TOPICS[connection.topic]
            bag_time = timestamp * 1e-9

            if kind == 'clock':
                data[kind].append([
                    bag_time,
                    stamp_seconds(msg.clock)
                ])
                continue

            if kind == 'truth':
                marker = next(
                    (
                        m for m in msg.markers
                        if m.ns == 'ground_truth'
                        and m.id == 0
                    ),
                    None
                )

                if marker is None:
                    continue

                position, rotation, yaw = pose_values(
                    marker.pose
                )

                # Convert chassis position to base_link position.
                position -= rotation @ CHASSIS_OFFSET

                data[kind].append([
                    bag_time,
                    stamp_seconds(marker.header.stamp),
                    position[0],
                    position[1],
                    yaw
                ])

            else:
                if msg.header.frame_id != 'odom':
                    raise ValueError(
                        f"Unexpected frame: {msg.header.frame_id}"
                    )

                position, _, yaw = pose_values(msg.pose.pose)

                data[kind].append([
                    bag_time,
                    stamp_seconds(msg.header.stamp),
                    position[0],
                    position[1],
                    yaw
                ])

    return {
        key: np.asarray(value, dtype=float)
        for key, value in data.items()
    }


def prepare_timestamps(data):
    """Convert zero-stamped markers to estimated simulation time."""
    clock = data['clock']

    if len(clock) < 2:
        raise ValueError('Insufficient clock data')

    if np.any(np.diff(clock[:, 1]) < 0):
        raise ValueError('Simulation clock reset inside recording')

    for kind in ('local', 'custom', 'gps', 'truth'):
        d = data[kind].copy()

        if len(d) < 2:
            raise ValueError(f'Insufficient {kind} data')

        # Zero timestamps require a bag-time -> simulation-time conversion.
        zero = d[:, 1] == 0

        valid = (
            ~zero
            | (
                (d[:, 0] >= clock[0, 0])
                & (d[:, 0] <= clock[-1, 0])
            )
        )

        d = d[valid]
        zero = d[:, 1] == 0

        d[zero, 1] = np.interp(
            d[zero, 0],
            clock[:, 0],
            clock[:, 1]
        )

        d = d[:, 1:]
        d = d[np.argsort(d[:, 0], kind='stable')]

        # Remove duplicate timestamps.
        _, indices = np.unique(
            d[:, 0],
            return_index=True
        )

        data[kind] = d[indices]

    return data


def align_ground_truth(truth):
    """Transform Gazebo base_link positions into the initial odom frame."""
    R0 = rotation_matrix(INITIAL_QUAT)

    initial_base = (
        INITIAL_POSITION - R0 @ CHASSIS_OFFSET
    )

    yaw0 = np.arctan2(R0[1, 0], R0[0, 0])

    c, s = np.cos(-yaw0), np.sin(-yaw0)

    R2 = np.array([
        [c, -s],
        [s, c]
    ])

    result = truth.copy()

    result[:, 1:3] = (
        R2 @ (truth[:, 1:3] - initial_base[:2]).T
    ).T

    result[:, 3] = wrap_angle(truth[:, 3] - yaw0)

    return result


def interpolate_pose(times, data):
    """Resample positions and headings at shared timestamps."""
    return np.column_stack([
        np.interp(times, data[:, 0], data[:, 1]),
        np.interp(times, data[:, 0], data[:, 2]),
        np.interp(
            times,
            data[:, 0],
            np.unwrap(data[:, 3])
        )
    ])


def evaluate(data):
    names = ['local', 'custom', 'gps', 'truth']

    # Restrict comparison to the interval covered by all sources.
    start = max(data[n][0, 0] for n in names)
    end = min(data[n][-1, 0] for n in names)

    if end <= start:
        raise ValueError('No overlapping timestamps')

    # Uniform 5 Hz grid for a fair comparison.
    times = np.arange(start, end, 0.2)

    poses = {
        n: interpolate_pose(times, data[n])
        for n in names
    }

    errors = {}
    metrics = {}

    print(f'\nEvaluation duration: {end-start:.2f} s')
    print(f'Comparison samples: {len(times)}')

    for name in ['local', 'custom', 'gps']:
        difference = (
            poses[name][:, :2] - poses['truth'][:, :2]
        )

        error = np.linalg.norm(difference, axis=1)
        errors[name] = error

        metrics[name] = {
            'rmse': np.sqrt(np.mean(error**2)),
            'mean': error.mean(),
            'max': error.max()
        }

        print(f'\n{name.upper()}')
        print(f"RMSE: {metrics[name]['rmse']:.4f} m")
        print(f"Mean error: {error.mean():.4f} m")
        print(f"Max error: {error.max():.4f} m")

        if name != 'gps':
            yaw_error = wrap_angle(
                poses[name][:, 2] - poses['truth'][:, 2]
            )

            heading_rmse = np.degrees(
                np.sqrt(np.mean(yaw_error**2))
            )

            print(f'Heading RMSE: {heading_rmse:.3f} deg')

    improvement = 100 * (
        1 - metrics['custom']['rmse']
        / metrics['local']['rmse']
    )

    print(f'\nPosition RMSE reduction: {improvement:.2f}%')

    return times - start, poses, errors


def plot_results(times, poses, errors):
    colors = {
        'local': 'tab:orange',
        'custom': 'tab:green',
        'gps': 'tab:blue',
        'truth': 'black'
    }

    # Plot 1: XY trajectory.
    plt.figure(figsize=(9, 7))

    for name, pose in poses.items():
        plt.plot(
            pose[:, 0],
            pose[:, 1],
            label=name,
            color=colors[name],
            alpha=0.5 if name == 'gps' else 1.0
        )

    plt.xlabel('X position (m)')
    plt.ylabel('Y position (m)')
    plt.title('Global EKF trajectory comparison')
    plt.axis('equal')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('trajectory_comparison.png', dpi=180)
    plt.close()

    # Plot 2: Position error over time.
    plt.figure(figsize=(11, 5))

    for name, error in errors.items():
        plt.plot(
            times, error,
            label=name,
            color=colors[name],
            alpha=0.6 if name == 'gps' else 1.0
        )

    plt.xlabel('Elapsed time (s)')
    plt.ylabel('Position error (m)')
    plt.title('Position error against Gazebo ground truth')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('position_errors.png', dpi=180)
    plt.close()

    # Plots 3 and 4: Individual position coordinates.
    for index, axis in enumerate(['X', 'Y']):
        plt.figure(figsize=(11, 5))

        for name, pose in poses.items():
            plt.plot(
                times, pose[:, index],
                label=name,
                color=colors[name]
            )

        plt.xlabel('Elapsed time (s)')
        plt.ylabel(f'{axis} position (m)')
        plt.title(f'{axis} position comparison')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'position_{axis.lower()}.png', dpi=180)
        plt.close()


if __name__ == '__main__':
    data = read_bag(sys.argv[1])

    print('Extracted message counts:')

    for name, values in data.items():
        print(f'{name}: {len(values)}')

    data = prepare_timestamps(data)
    data['truth'] = align_ground_truth(data['truth'])

    times, poses, errors = evaluate(data)

    plot_results(times, poses, errors)

    print('\nSaved four evaluation plots.')

    np.savez(
        'global_evaluation.npz',
        times=times,
        **poses,
        **{
            f'{name}_error': error
            for name, error in errors.items()
        }
    )

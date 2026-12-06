
"""Experimental GPS + IMU global EKF ROS 2 node.

Supports asynchronous local velocity, GPS position and
optional IMU heading measurements.

Runs independently of the team's localization stack.
Does not publish TF or require SLAM.
"""

import heapq
import itertools
import math

import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu

from ekf_global import GlobalEKF
from ekf import wrap_angle


def quaternion_to_yaw(q):

    quat = np.array([q.x, q.y, q.z, q.w])

    if not np.all(np.isfinite(quat)):
        return float('nan')

    norm = np.linalg.norm(quat)

    if norm < 1e-8:
        return float('nan')

    x, y, z, w = quat / norm

    return math.atan2(
        2.0 * (w*z + x*y),
        1.0 - 2.0 * (y*y + z*z)
    )


def stamp_ns(msg):

    return (
        msg.header.stamp.sec * 1_000_000_000
        + msg.header.stamp.nanosec
    )


class GlobalEKFNode(Node):

    def __init__(self):

        super().__init__('global_ekf_custom')

        # Conservative defaults. Simulation tuning must
        # be explicitly enabled through launch parameters.
        defaults = {
            'gps_covariance_scale': 1.0,
            'enable_imu_heading': False,
            'heading_std': 0.05,
            'heading_interval': 0.1,
            'heading_offset': 0.0,
            'buffer_delay': 0.3,
            'velocity_variance_floor': 0.01,
            'angular_variance_floor': 0.0001
        }

        for name, value in defaults.items():
            self.declare_parameter(name, value)

        self.gps_scale = self.parameter(
            'gps_covariance_scale'
        )

        self.heading_enabled = self.parameter(
            'enable_imu_heading'
        )

        self.heading_std = self.parameter(
            'heading_std'
        )

        self.heading_offset = self.parameter(
            'heading_offset'
        )

        self.heading_interval_ns = int(
            self.parameter('heading_interval') * 1e9
        )

        self.delay_ns = int(
            self.parameter('buffer_delay') * 1e9
        )

        self.v_floor = self.parameter(
            'velocity_variance_floor'
        )

        self.w_floor = self.parameter(
            'angular_variance_floor'
        )

        positive = [
            self.gps_scale,
            self.heading_std,
            self.v_floor,
            self.w_floor,
            self.parameter('heading_interval')
        ]

        if not all(
            np.isfinite(v) and v > 0 for v in positive
        ):
            raise ValueError('Invalid EKF parameters')

        if self.delay_ns < 0:
            raise ValueError('Invalid buffer delay')

        self.Q = np.diag([
            0.01,
            0.01,
            0.005,
            0.05,
            0.01
        ])

        self.ekf = None
        self.last_stamp = None
        self.last_clock = None
        self.last_heading_stamp = None

        self.queue = []
        self.sequence = itertools.count()

        self.gps_accepted = 0
        self.gps_rejected = 0

        self.heading_accepted = 0
        self.heading_rejected = 0

        self.late_messages = 0

        self.publisher = self.create_publisher(
            Odometry,
            '/odometry/global_custom',
            10
        )

        self.local_sub = self.create_subscription(
            Odometry,
            '/odometry/local',
            self.local_callback,
            qos_profile_sensor_data
        )

        self.gps_sub = self.create_subscription(
            Odometry,
            '/odometry/gps_test',
            self.gps_callback,
            qos_profile_sensor_data
        )

        if self.heading_enabled:

            self.imu_sub = self.create_subscription(
                Imu,
                '/imu/data',
                self.imu_callback,
                qos_profile_sensor_data
            )

        self.timer = self.create_timer(
            0.02, self.process_queue
        )

        self.log_timer = self.create_timer(
            5.0, self.report_status
        )

        self.get_logger().info(
            'Custom GPS global EKF started'
        )

        self.get_logger().info(
            f'GPS scale={self.gps_scale}, '
            f'heading enabled={self.heading_enabled}, '
            f'heading std={self.heading_std} rad'
        )

    def parameter(self, name):

        return self.get_parameter(name).value

    def enqueue(self, kind, msg):

        timestamp = stamp_ns(msg)

        if timestamp <= 0:
            return

        heapq.heappush(
            self.queue,
            (
                timestamp,
                next(self.sequence),
                kind,
                msg
            )
        )

    def local_callback(self, msg):

        if (
            msg.header.frame_id != 'odom'
            or msg.child_frame_id != 'base_link'
        ):
            return

        self.enqueue('local', msg)

    def gps_callback(self, msg):

        if msg.header.frame_id != 'odom':
            return

        self.enqueue('gps', msg)

    def imu_callback(self, msg):

        # -1 means orientation is unavailable.
        if msg.orientation_covariance[0] == -1:
            return

        yaw = quaternion_to_yaw(msg.orientation)

        if not np.isfinite(yaw):
            return

        self.enqueue('heading', msg)

    def initialize(self, msg, timestamp):

        pose = msg.pose.pose
        twist = msg.twist.twist

        yaw = quaternion_to_yaw(
            pose.orientation
        )

        x0 = np.array([
            pose.position.x,
            pose.position.y,
            yaw,
            twist.linear.x,
            twist.angular.z
        ])

        if not np.all(np.isfinite(x0)):
            return

        P0 = np.diag([
            4.0,
            4.0,
            0.1,
            0.1,
            0.01
        ])

        self.ekf = GlobalEKF(x0, P0, self.Q)
        self.last_stamp = timestamp

        self.get_logger().info(
            f'Initialized at x={x0[0]:.3f}, '
            f'y={x0[1]:.3f}, yaw={yaw:.3f}'
        )

    def reset_filter(self):

        self.queue.clear()

        self.ekf = None
        self.last_stamp = None
        self.last_heading_stamp = None

        self.gps_accepted = 0
        self.gps_rejected = 0

        self.heading_accepted = 0
        self.heading_rejected = 0

        self.late_messages = 0

    def process_queue(self):

        now = self.get_clock().now().nanoseconds

        if now <= 0:
            return

        if (
            self.last_clock is not None
            and now < self.last_clock
        ):

            self.reset_filter()

            self.get_logger().warn(
                'Simulation time reset'
            )

        self.last_clock = now

        cutoff = now - self.delay_ns

        latest_message = None

        while self.queue and self.queue[0][0] <= cutoff:

            timestamp, _, kind, msg = heapq.heappop(
                self.queue
            )

            if self.ekf is None:

                if kind == 'local':

                    self.initialize(msg, timestamp)

                    if self.ekf is not None:
                        latest_message = msg

                continue

            if timestamp < self.last_stamp:

                self.late_messages += 1
                continue

            # Downsample IMU heading measurements.
            if kind == 'heading':

                if (
                    self.last_heading_stamp is not None
                    and timestamp - self.last_heading_stamp
                    < self.heading_interval_ns
                ):
                    continue

                self.last_heading_stamp = timestamp

            dt = (
                timestamp - self.last_stamp
            ) / 1e9

            while dt > 0:

                step = min(dt, 0.05)

                self.ekf.predict(step)

                dt -= step

            self.last_stamp = timestamp

            if kind == 'local':

                self.update_local(msg)

            elif kind == 'gps':

                self.update_gps(msg)

            elif kind == 'heading':

                self.update_heading(msg)

            latest_message = msg

        if latest_message is not None:

            self.publish_estimate(
                latest_message.header.stamp
            )

    def update_local(self, msg):

        twist = msg.twist.twist

        v = twist.linear.x
        w = twist.angular.z

        if not np.all(np.isfinite([v, w])):
            return

        C = np.asarray(
            msg.twist.covariance,
            dtype=float
        ).reshape(6, 6)

        R = C[
            np.ix_([0, 5], [0, 5])
        ].copy()

        if not np.all(np.isfinite(R)):
            return

        if np.any(np.diag(R) < 0):
            return

        R = 0.5 * (R + R.T)

        R[0, 0] = max(R[0, 0], self.v_floor)
        R[1, 1] = max(R[1, 1], self.w_floor)

        if np.any(np.linalg.eigvalsh(R) <= 0):
            return

        self.ekf.update_velocity(v, w, R)

    def update_gps(self, msg):

        pose = msg.pose.pose

        C = np.asarray(
            msg.pose.covariance,
            dtype=float
        ).reshape(6, 6)

        R = C[:2, :2].copy()

        if not np.all(np.isfinite(R)):

            self.gps_rejected += 1
            return

        R = 0.5 * (R + R.T)

        R *= self.gps_scale

        accepted = self.ekf.update_gps(
            pose.position.x,
            pose.position.y,
            R
        )

        if accepted:

            self.gps_accepted += 1

        else:

            self.gps_rejected += 1

    def update_heading(self, msg):

        yaw = quaternion_to_yaw(
            msg.orientation
        )

        if not np.isfinite(yaw):

            self.heading_rejected += 1
            return

        # The simulation IMU heading is relative to
        # the original rover orientation.
        yaw = wrap_angle(
            yaw + self.heading_offset
        )

        accepted = self.ekf.update_heading(
            yaw,
            self.heading_std**2
        )

        if accepted:

            self.heading_accepted += 1

        else:

            self.heading_rejected += 1

    def publish_estimate(self, stamp):

        x, y, yaw, v, w = self.ekf.f.x
        P = self.ekf.f.P

        msg = Odometry()

        msg.header.stamp = stamp

        # Experimental frame only. Not yet the
        # production map-frame localization output.
        msg.header.frame_id = 'odom'
        msg.child_frame_id = 'base_link'

        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)

        msg.pose.pose.orientation.z = math.sin(
            yaw / 2
        )

        msg.pose.pose.orientation.w = math.cos(
            yaw / 2
        )

        msg.twist.twist.linear.x = float(v)
        msg.twist.twist.angular.z = float(w)

        pose_cov = np.eye(6) * 1e6

        pose_cov[
            np.ix_([0, 1, 5], [0, 1, 5])
        ] = P[
            np.ix_([0, 1, 2], [0, 1, 2])
        ]

        twist_cov = np.eye(6) * 1e6

        twist_cov[
            np.ix_([0, 5], [0, 5])
        ] = P[
            np.ix_([3, 4], [3, 4])
        ]

        msg.pose.covariance = (
            pose_cov.flatten().tolist()
        )

        msg.twist.covariance = (
            twist_cov.flatten().tolist()
        )

        self.publisher.publish(msg)

    def report_status(self):

        if self.ekf is None:

            self.get_logger().info(
                'Waiting for local odometry'
            )

            return

        x, y, yaw, v, w = self.ekf.f.x

        self.get_logger().info(
            f'Pose: ({x:.3f}, {y:.3f}), '
            f'yaw={math.degrees(yaw):.2f} deg | '
            f'GPS acc={self.gps_accepted}, '
            f'rej={self.gps_rejected} | '
            f'Heading acc={self.heading_accepted}, '
            f'rej={self.heading_rejected} | '
            f'Late={self.late_messages}'
        )


def main(args=None):

    rclpy.init(args=args)

    node = GlobalEKFNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == '__main__':

    main()

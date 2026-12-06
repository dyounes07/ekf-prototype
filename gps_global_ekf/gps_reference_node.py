
"""ROS 2 interface for deterministic GPS conversion."""

import math
import bisect
import heapq
import itertools

import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import NavSatFix, Imu
from nav_msgs.msg import Odometry

from gps_reference import GPSReference


def stamp_ns(msg):

    return (
        msg.header.stamp.sec * 1_000_000_000
        + msg.header.stamp.nanosec
    )


def quaternion_to_yaw(q):

    quat = np.array([q.x, q.y, q.z, q.w])

    if not np.all(np.isfinite(quat)):
        return np.nan

    norm = np.linalg.norm(quat)

    if norm < 1e-8:
        return np.nan

    x, y, z, w = quat / norm

    return math.atan2(
        2.0 * (w*z + x*y),
        1.0 - 2.0 * (y*y + z*z)
    )


class GPSReferenceNode(Node):

    def __init__(self):

        super().__init__('gps_reference_custom')

        # Require explicit activation of the reference.
        defaults = {
            'reference_configured': False,
            'latitude_origin': 0.0,
            'longitude_origin': 0.0,
            'world_heading': 0.0,
            'map_origin_x': 0.0,
            'map_origin_y': 0.0,
            'map_origin_yaw': 0.0,
            'antenna_x': 0.102,
            'antenna_y': 0.027,
            'heading_offset': 0.0,
            'max_heading_age': 0.1,
            'buffer_delay': 0.1,
            'gps_frame': 'gps_link',
            'imu_frame': 'imu_link',
            'output_frame': 'odom'
        }

        for name, value in defaults.items():
            self.declare_parameter(name, value)

        if not self.param('reference_configured'):
            raise ValueError(
                'An explicit geographic reference is required'
            )

        self.reference = GPSReference(
            latitude_origin=self.param('latitude_origin'),
            longitude_origin=self.param('longitude_origin'),
            world_heading=self.param('world_heading'),
            map_origin_x=self.param('map_origin_x'),
            map_origin_y=self.param('map_origin_y'),
            map_origin_yaw=self.param('map_origin_yaw'),
            antenna_x=self.param('antenna_x'),
            antenna_y=self.param('antenna_y')
        )

        self.heading_offset = self.param('heading_offset')

        self.max_heading_age = int(
            self.param('max_heading_age') * 1e9
        )

        self.delay_ns = int(
            self.param('buffer_delay') * 1e9
        )

        self.gps_frame = self.param('gps_frame')
        self.imu_frame = self.param('imu_frame')
        self.output_frame = self.param('output_frame')

        if self.max_heading_age <= 0 or self.delay_ns < 0:
            raise ValueError('Invalid timing parameters')

        if not math.isfinite(self.heading_offset):
            raise ValueError('Invalid heading offset')

        self.heading_times = []
        self.heading_values = []

        self.queue = []
        self.sequence = itertools.count()

        self.last_clock = None
        self.last_gps_stamp = None

        self.accepted = 0
        self.rejected = 0
        self.missing_heading = 0
        self.late = 0

        self.publisher = self.create_publisher(
            Odometry,
            '/odometry/gps_deterministic',
            10
        )

        self.gps_sub = self.create_subscription(
            NavSatFix,
            '/gps/fix_cov',
            self.gps_callback,
            qos_profile_sensor_data
        )

        self.imu_sub = self.create_subscription(
            Imu,
            '/imu/data',
            self.imu_callback,
            qos_profile_sensor_data
        )

        self.timer = self.create_timer(
            0.02,
            self.process_queue
        )

        self.log_timer = self.create_timer(
            5.0,
            self.report_status
        )

        self.get_logger().info(
            'Deterministic GPS reference initialized'
        )

        self.get_logger().info(
            f'Output frame: {self.output_frame}'
        )

    def param(self, name):

        return self.get_parameter(name).value

    def imu_callback(self, msg):

        if msg.header.frame_id != self.imu_frame:
            return

        if msg.orientation_covariance[0] == -1:
            return

        t = stamp_ns(msg)

        if t <= 0:
            return

        yaw = quaternion_to_yaw(msg.orientation)

        if not np.isfinite(yaw):
            return

        yaw += self.heading_offset

        index = bisect.bisect_left(
            self.heading_times, t
        )

        if (
            index < len(self.heading_times)
            and self.heading_times[index] == t
        ):
            self.heading_values[index] = yaw
        else:
            self.heading_times.insert(index, t)
            self.heading_values.insert(index, yaw)

        # Retain five seconds of heading history.
        cutoff = self.heading_times[-1] - 5_000_000_000

        old = bisect.bisect_left(
            self.heading_times, cutoff
        )

        if old:
            del self.heading_times[:old]
            del self.heading_values[:old]

    def gps_callback(self, msg):

        if msg.header.frame_id != self.gps_frame:
            self.rejected += 1
            return

        if msg.status.status < 0:
            self.rejected += 1
            return

        if not np.all(np.isfinite([
            msg.latitude,
            msg.longitude
        ])):
            self.rejected += 1
            return

        t = stamp_ns(msg)

        if t <= 0:
            self.rejected += 1
            return

        heapq.heappush(
            self.queue,
            (t, next(self.sequence), msg)
        )

    def heading_at(self, timestamp):

        index = bisect.bisect_right(
            self.heading_times, timestamp
        ) - 1

        if index < 0:
            return None

        age = timestamp - self.heading_times[index]

        if age > self.max_heading_age:
            return None

        return self.heading_values[index]

    def process_queue(self):

        now = self.get_clock().now().nanoseconds

        if now <= 0:
            return

        if (
            self.last_clock is not None
            and now < self.last_clock
        ):
            self.queue.clear()
            self.heading_times.clear()
            self.heading_values.clear()

            self.last_gps_stamp = None

            self.get_logger().warn(
                'Clock reset: cleared sensor history'
            )

        self.last_clock = now

        cutoff = now - self.delay_ns

        while (
            self.queue
            and self.queue[0][0] <= cutoff
        ):

            t, _, msg = heapq.heappop(self.queue)

            if (
                self.last_gps_stamp is not None
                and t <= self.last_gps_stamp
            ):
                self.late += 1
                continue

            self.last_gps_stamp = t

            yaw = self.heading_at(t)

            if yaw is None:
                self.missing_heading += 1
                continue

            self.convert_and_publish(msg, yaw)

    def convert_and_publish(self, msg, yaw):

        try:

            if msg.position_covariance_type == 0:
                raise ValueError('Unknown GPS covariance')

            C = np.asarray(
                msg.position_covariance,
                dtype=float
            ).reshape(3, 3)

            R = self.reference.covariance_to_map(C)

            if np.any(np.linalg.eigvalsh(R) <= 0):
                raise ValueError('Invalid GPS covariance')

            position = self.reference.gps_to_map(
                msg.latitude,
                msg.longitude,
                yaw
            )

        except (ValueError, np.linalg.LinAlgError):

            self.rejected += 1
            return

        odom = Odometry()

        # Preserve the original sensor timestamp.
        odom.header.stamp = msg.header.stamp
        odom.header.frame_id = self.output_frame

        odom.pose.pose.position.x = float(position[0])
        odom.pose.pose.position.y = float(position[1])

        odom.pose.pose.orientation.w = 1.0

        # Only x and y are GPS measurements.
        # Do not treat the placeholder yaw as measured.
        covariance = np.eye(6) * 1e6
        covariance[:2, :2] = R

        odom.pose.covariance = (
            covariance.flatten().tolist()
        )

        odom.twist.covariance = (
            (np.eye(6) * 1e6).flatten().tolist()
        )

        self.publisher.publish(odom)

        self.accepted += 1

    def report_status(self):

        self.get_logger().info(
            f'GPS published={self.accepted} | '
            f'Invalid={self.rejected} | '
            f'Missing heading={self.missing_heading} | '
            f'Late={self.late} | '
            f'Queued={len(self.queue)}'
        )


def main(args=None):

    rclpy.init(args=args)

    node = None

    try:

        node = GPSReferenceNode()
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':

    main()

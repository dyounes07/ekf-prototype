#!/usr/bin/env python3
"""our global EKF as a ROS 2 node. odometry and gps, no slam (still being tested)

subscribes: /odometry/local (Odometry, odom frame), /gps/fix_cov (NavSatFix)
publishes:  /odometry/global_py (Odometry, map frame) and, only if publish_tf
            is true, the map to odom transform

safe by default, like the local node: it publishes on /odometry/global_py and
does not publish map to odom, so it can run next to the real ekf_global.
(turn the real one off first before setting publish_tf:=true)

where the gps to map conversion comes from: gps_static_transform already
publishes a static utm to map transform (datum and heading), so by default we read
that from tf, which means we always agree with it. if tf isn't up you can give
datum_lat / datum_lon / heading_deg yourself.

run (inside the container, ROS sourced, files in the same folder):
    python3 ekf_global_node.py --ros-args -p use_sim_time:=true
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from nav_msgs.msg import Odometry
from sensor_msgs.msg import NavSatFix, NavSatStatus
from geometry_msgs.msg import TransformStamped
from tf2_ros import Buffer, TransformListener, TransformBroadcaster

from global_glue import GlobalRunner, latlon_to_map, std_from_cov, std_from_pose_cov
from ros_glue import yaw_from_quat, quat_from_yaw, ros_covariances, IX, IY, ITH, IV, IW


class EkfGlobalNode(Node):
    def __init__(self):
        super().__init__('ekf_global_py')

        self.declare_parameter('odom_topic', '/odometry/local')
        self.declare_parameter('gps_topic', '/gps/fix_cov')
        # gps_mode fix: we turn lat/lon into map x, y ourselves (needs the datum)
        # gps_mode odom: navsat_transform already did it, we read /odometry/gps
        self.declare_parameter('gps_mode', 'fix')
        self.declare_parameter('gps_odom_topic', '/odometry/gps')
        self.declare_parameter('output_topic', '/odometry/global_py')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('utm_frame', 'utm')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('publish_tf', False)
        # only used if the utm to map tf isn't available. 0/0 = not set
        self.declare_parameter('datum_lat', 0.0)
        self.declare_parameter('datum_lon', 0.0)
        self.declare_parameter('heading_deg', 0.0)       # ENU degrees, same meaning as manual_heading_deg
        self.declare_parameter('gps_default_std', 5.0)   # used if the fix has no covariance
        self.declare_parameter('gps_min_std', 0.5)
        self.declare_parameter('q_diag', [1e-3, 1e-3, 1e-4, 1e-1, 1e-1])
        self.declare_parameter('init_pos_std', 5.0)
        self.declare_parameter('init_yaw_var', 0.5)
        self.declare_parameter('r_v_std', 0.05)
        self.declare_parameter('r_w_std', 0.05)

        g = self.get_parameter
        self.map_frame = g('map_frame').value
        self.odom_frame = g('odom_frame').value
        self.utm_frame = g('utm_frame').value
        self.base_frame = g('base_frame').value
        self.publish_tf = g('publish_tf').value

        self.runner = GlobalRunner(
            Q=np.diag(g('q_diag').value),
            P0_yaw=g('init_yaw_var').value,
            R_v=g('r_v_std').value, R_w=g('r_w_std').value,
            init_pos_std=g('init_pos_std').value,
        )

        self.datum = None            # (e0, n0, yaw_enu) once known
        self.zone = None
        self.n_gps = 0
        self.n_gps_used = 0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_br = TransformBroadcaster(self) if self.publish_tf else None

        self.create_subscription(Odometry, g('odom_topic').value, self.on_odom, 10)
        self.gps_mode = g('gps_mode').value
        if self.gps_mode == 'odom':
            self.create_subscription(Odometry, g('gps_odom_topic').value, self.on_gps_odom, 10)
        else:
            self.create_subscription(NavSatFix, g('gps_topic').value, self.on_gps, qos_profile_sensor_data)
        self.pub = self.create_publisher(Odometry, g('output_topic').value, 10)
        self.create_timer(10.0, self.report)
        self.get_logger().info(f"ekf_global_py up. publish_tf={self.publish_tf}, "
                               f"output={g('output_topic').value}")

    @staticmethod
    def stamp_to_sec(stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    # datum, where is the map relative to utm?
    def get_datum(self, fix):
        if self.datum is not None:
            return self.datum
        try:
            # static tf from gps_static_transform, utm to map
            tf = self.tf_buffer.lookup_transform(self.utm_frame, self.map_frame, Time())
            q = tf.transform.rotation
            self.datum = (tf.transform.translation.x, tf.transform.translation.y,
                          yaw_from_quat(q.x, q.y, q.z, q.w))
            self.get_logger().info(f"datum from tf utm to map: E={self.datum[0]:.2f} "
                                   f"N={self.datum[1]:.2f} yaw={math.degrees(self.datum[2]):.1f} deg")
            return self.datum
        except Exception:
            pass
        lat, lon = self.get_parameter('datum_lat').value, self.get_parameter('datum_lon').value
        if lat == 0.0 and lon == 0.0:
            self.get_logger().warn("no utm to map tf yet and no datum_lat/lon set, skipping gps",
                                   throttle_duration_sec=5.0)
            return None
        import utm
        e0, n0, zone, _ = utm.from_latlon(lat, lon)
        self.zone = zone
        self.datum = (e0, n0, math.radians(self.get_parameter('heading_deg').value))
        self.get_logger().info(f"datum from parameters: E={e0:.2f} N={n0:.2f}")
        return self.datum

    # callbacks
    def on_gps(self, msg):
        if msg.status.status == NavSatStatus.STATUS_NO_FIX:
            return
        datum = self.get_datum(msg)
        if datum is None or self.runner.g is None:
            return
        if self.zone is None:
            import utm
            # the datum was made in some utm zone and we don't get told which. the first fix
            # is almost always in the same one, but near a zone edge it can be the one next
            # door, which would put us hundreds of km off. so try the neighbours too and
            # keep the zone that lands the first fix closest to the map origin
            z0 = utm.from_latlon(msg.latitude, msg.longitude)[2]
            best = None
            for z in {(z0 - 2) % 60 + 1, z0, z0 % 60 + 1}:
                x, y = latlon_to_map(msg.latitude, msg.longitude, datum[0], datum[1], datum[2], z)
                if best is None or math.hypot(x, y) < best[0]:
                    best = (math.hypot(x, y), z)
            self.zone = best[1]
            self.get_logger().info(f"using utm zone {self.zone}")
        x, y = latlon_to_map(msg.latitude, msg.longitude, datum[0], datum[1], datum[2], self.zone)
        std = std_from_cov(msg.position_covariance,
                           self.get_parameter('gps_default_std').value,
                           self.get_parameter('gps_min_std').value)
        self.n_gps += 1
        if self.runner.handle_gps(self.stamp_to_sec(msg.header.stamp), x, y, std):
            self.n_gps_used += 1

    def on_gps_odom(self, msg):
        # navsat_transform output. it's already x, y in its world frame so no datum
        # needed. the frame has to be our map frame though, if it says odom then
        # navsat_transform's world_frame is set wrong for us
        if msg.header.frame_id != self.map_frame:
            self.get_logger().warn(f"/odometry/gps is in frame '{msg.header.frame_id}', "
                                   f"not '{self.map_frame}', skipping it",
                                   throttle_duration_sec=5.0)
            return
        if self.runner.g is None:
            return
        std = std_from_pose_cov(msg.pose.covariance,
                                self.get_parameter('gps_default_std').value,
                                self.get_parameter('gps_min_std').value)
        self.n_gps += 1
        if self.runner.handle_gps(self.stamp_to_sec(msg.header.stamp),
                                  msg.pose.pose.position.x, msg.pose.pose.position.y, std):
            self.n_gps_used += 1

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
        t = self.stamp_to_sec(msg.header.stamp)
        if self.runner.handle_odom(t, p.x, p.y, yaw,
                                   msg.twist.twist.linear.x, msg.twist.twist.angular.z):
            self.publish(msg.header.stamp)

    def report(self):
        if self.n_gps:
            self.get_logger().info(f"gps fixes used: {self.n_gps_used}/{self.n_gps}")

    # output
    def publish(self, stamp):
        x, P = self.runner.g.f.x, self.runner.g.f.P
        pose_cov, twist_cov = ros_covariances(P)
        out = Odometry()
        out.header.stamp = stamp
        out.header.frame_id = self.map_frame
        out.child_frame_id = self.base_frame
        out.pose.pose.position.x = float(x[IX])
        out.pose.pose.position.y = float(x[IY])
        qx, qy, qz, qw = quat_from_yaw(x[ITH])
        out.pose.pose.orientation.x, out.pose.pose.orientation.y = qx, qy
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = qz, qw
        out.pose.covariance = pose_cov
        out.twist.twist.linear.x = float(x[IV])
        out.twist.twist.angular.z = float(x[IW])
        out.twist.covariance = twist_cov
        self.pub.publish(out)

        if self.tf_br is not None:                    # map to odom
            mo = self.runner.map_T_odom
            qx, qy, qz, qw = quat_from_yaw(mo[2])
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = self.map_frame
            t.child_frame_id = self.odom_frame
            t.transform.translation.x = float(mo[0])
            t.transform.translation.y = float(mo[1])
            t.transform.rotation.x, t.transform.rotation.y = qx, qy
            t.transform.rotation.z, t.transform.rotation.w = qz, qw
            self.tf_br.sendTransform(t)


def main():
    rclpy.init()
    node = EkfGlobalNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()

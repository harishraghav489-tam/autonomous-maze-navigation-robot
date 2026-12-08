import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


def _yaw_from_quat(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class VelocityTesterNode(Node):
    """Runs a safe movement test sequence (forward, stop, left, right) with watchdog."""

    def __init__(self) -> None:
        super().__init__('velocity_tester')
        self.declare_parameter('sensor_timeout_sec', 1.5)
        self._sensor_timeout = float(self.get_parameter('sensor_timeout_sec').value)

        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self._latest_odom = None
        self._latest_scan = None
        self._last_odom_t = None
        self._last_scan_t = None

        self.create_subscription(
            Odometry, '/odom', self._odom_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data
        )

    def _odom_cb(self, msg: Odometry) -> None:
        self._latest_odom = msg
        self._last_odom_t = time.monotonic()

    def _scan_cb(self, msg: LaserScan) -> None:
        self._latest_scan = msg
        self._last_scan_t = time.monotonic()

    def stop_robot(self) -> None:
        msg = Twist()
        for _ in range(3):
            self._cmd_pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)

    def _front_dist(self) -> float:
        if self._latest_scan is None or not self._latest_scan.ranges:
            return float('nan')
        r = self._latest_scan.ranges
        n = len(r)
        c = n // 2
        vals = [r[(c + i) % n] for i in range(-10, 11) if math.isfinite(r[(c + i) % n])]
        return min(vals) if vals else self._latest_scan.range_max

    def _pose_tuple(self):
        if self._latest_odom is None:
            return (float('nan'), float('nan'), float('nan'))
        p = self._latest_odom.pose.pose.position
        yaw = math.degrees(_yaw_from_quat(self._latest_odom.pose.pose.orientation))
        return (p.x, p.y, yaw)

    def wait_for_sensors(self, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self._latest_odom is not None and self._latest_scan is not None:
                return True
        return False

    def drive_for(self, label: str, linear_x: float, angular_z: float, duration: float) -> bool:
        cmd = Twist()
        cmd.linear.x = linear_x
        cmd.angular.z = angular_z
        start = time.monotonic()
        while (time.monotonic() - start) < duration:
            now = time.monotonic()
            if (
                self._last_odom_t is None
                or (now - self._last_odom_t) > self._sensor_timeout
                or self._last_scan_t is None
                or (now - self._last_scan_t) > self._sensor_timeout
            ):
                self.get_logger().error(
                    f'Communication timeout during "{label}"! Stopping robot safely.'
                )
                self.stop_robot()
                return False
            self._cmd_pub.publish(cmd)
            rclpy.spin_once(self, timeout_sec=0.05)
        return True

    def run_sequence(self) -> None:
        self.get_logger().info('Waiting for /odom and /scan...')
        if not self.wait_for_sensors(timeout=10.0):
            self.get_logger().error('Timed out waiting for initial /odom or /scan.')
            self.stop_robot()
            return

        x0, y0, yaw0 = self._pose_tuple()
        f0 = self._front_dist()
        self.get_logger().info(
            f'[INIT] odom=({x0:.3f}, {y0:.3f}, yaw={yaw0:.1f}deg) front_scan={f0:.3f}m'
        )

        steps = [
            ('FORWARD', 0.35, 0.0, 1.5),
            ('STOP', 0.0, 0.0, 0.5),
            ('ROTATE_LEFT', 0.0, 1.0, 1.2),
            ('STOP', 0.0, 0.0, 0.5),
            ('ROTATE_RIGHT', 0.0, -1.0, 1.2),
            ('STOP', 0.0, 0.0, 0.5),
        ]
        for label, vx, wz, dur in steps:
            ok = self.drive_for(label, vx, wz, dur)
            if not ok:
                return
            x, y, yaw = self._pose_tuple()
            f = self._front_dist()
            self.get_logger().info(
                f'[{label}] odom=({x:.3f}, {y:.3f}, yaw={yaw:.1f}deg) front_scan={f:.3f}m'
            )

        self.stop_robot()
        self.get_logger().info('Velocity test sequence completed cleanly.')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VelocityTesterNode()
    try:
        node.run_sequence()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

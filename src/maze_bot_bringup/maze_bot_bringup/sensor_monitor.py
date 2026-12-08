import math
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, LaserScan


def _yaw_from_quat(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class SensorMonitorNode(Node):
    """Monitors /scan, /odom, and /imu with sensor QoS and staleness timeouts."""

    def __init__(self) -> None:
        super().__init__('sensor_monitor')
        self.declare_parameter('timeout_sec', 1.5)
        self._timeout = float(self.get_parameter('timeout_sec').value)

        self._last_scan = None
        self._last_odom = None
        self._last_imu = None
        self._t_scan = None
        self._t_odom = None
        self._t_imu = None

        self.create_subscription(
            LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            Odometry, '/odom', self._odom_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            Imu, '/imu', self._imu_cb, qos_profile_sensor_data
        )

        self.create_timer(1.0, self._report)
        self.get_logger().info('SensorMonitorNode started (listening to /scan, /odom, /imu).')

    def _scan_cb(self, msg: LaserScan) -> None:
        self._last_scan = msg
        self._t_scan = time.monotonic()

    def _odom_cb(self, msg: Odometry) -> None:
        self._last_odom = msg
        self._t_odom = time.monotonic()

    def _imu_cb(self, msg: Imu) -> None:
        self._last_imu = msg
        self._t_imu = time.monotonic()

    @staticmethod
    def _sector_min(ranges, start_deg: int, end_deg: int, max_range: float) -> float:
        n = len(ranges)
        if n == 0:
            return max_range
        vals = []
        for deg in range(start_deg, end_deg + 1):
            idx = int((deg % 360) * n / 360) % n
            r = ranges[idx]
            if math.isfinite(r) and r > 0.05:
                vals.append(r)
        return min(vals) if vals else max_range

    def _report(self) -> None:
        now = time.monotonic()
        stale = []
        for name, ts in (('scan', self._t_scan), ('odom', self._t_odom), ('imu', self._t_imu)):
            if ts is None:
                stale.append(f'{name}:no_data')
            elif (now - ts) > self._timeout:
                stale.append(f'{name}:stale({now - ts:.1f}s)')

        if stale:
            self.get_logger().warn(f'Sensor timeout/missing: {", ".join(stale)}')

        if self._last_scan is not None:
            r = self._last_scan.ranges
            rmax = self._last_scan.range_max
            # Gazebo LaserScan -pi..+pi: index 0 is back (-180 deg), index n/2 is front (0 deg)
            n = len(r)
            front_idx = n // 2
            left_idx = (3 * n) // 4
            right_idx = n // 4
            half_w = max(1, n // 24)

            def _win_min(center):
                vals = [
                    r[(center + i) % n]
                    for i in range(-half_w, half_w + 1)
                    if math.isfinite(r[(center + i) % n]) and r[(center + i) % n] > 0.05
                ]
                return min(vals) if vals else rmax

            scan_str = (
                f'front={_win_min(front_idx):.2f}m '
                f'left={_win_min(left_idx):.2f}m '
                f'right={_win_min(right_idx):.2f}m'
            )
        else:
            scan_str = 'scan=N/A'

        if self._last_odom is not None:
            p = self._last_odom.pose.pose.position
            yaw = math.degrees(_yaw_from_quat(self._last_odom.pose.pose.orientation))
            v = self._last_odom.twist.twist
            odom_str = (
                f'pos=({p.x:.3f},{p.y:.3f}) yaw={yaw:.1f}deg '
                f'vel=({v.linear.x:.2f},{v.angular.z:.2f})'
            )
        else:
            odom_str = 'odom=N/A'

        imu_str = (
            f'imu_wz={self._last_imu.angular_velocity.z:.3f}'
            if self._last_imu is not None
            else 'imu=N/A'
        )
        self.get_logger().info(f'{odom_str} | {scan_str} | {imu_str}')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SensorMonitorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

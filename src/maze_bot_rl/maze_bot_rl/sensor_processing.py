from dataclasses import dataclass
import math
import time
from typing import Dict, Optional, Tuple

import numpy as np
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


def normalize_angle(angle: float) -> float:
    """Wrap an angle in radians to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quaternion(q) -> float:
    """Extract yaw (radians) from a geometry_msgs Quaternion."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


@dataclass
class Observation:
    """Processed sensor observation used by StateEncoder and MazeEnvironment."""

    left_dist: float
    front_dist: float
    right_dist: float
    back_dist: float
    min_dist: float
    robot_x: float
    robot_y: float
    robot_yaw: float
    linear_vel: float
    angular_vel: float
    sim_time_sec: float
    is_valid: bool


class SensorProcessor:
    """Subscribes to /scan and /odom, filters invalid readings, and tracks world pose."""

    def __init__(self, node: Node, sensor_cfg: Dict) -> None:
        self._node = node
        self._min_valid = float(sensor_cfg.get('lidar_min_valid', 0.12))
        self._max_range = float(sensor_cfg.get('lidar_max_range', 10.0))
        self._timeout_sec = float(sensor_cfg.get('sensor_timeout_sec', 2.0))

        regions = sensor_cfg.get('regions', {})
        self._front_deg = tuple(regions.get('front', [-35.0, 35.0]))
        self._left_deg = tuple(regions.get('left', [35.0, 135.0]))
        self._right_deg = tuple(regions.get('right', [-135.0, -35.0]))
        self._back_abs_min = float(regions.get('back_abs_min_deg', 135.0))

        self._latest_scan: Optional[LaserScan] = None
        self._latest_odom: Optional[Odometry] = None
        self._scan_seq: int = 0
        self._odom_seq: int = 0
        self._last_scan_wall: Optional[float] = None
        self._last_odom_wall: Optional[float] = None

        # Baseline for mapping DiffDrive integrated /odom to episode world pose
        self._raw_base = (0.0, 0.0, 0.0)
        self._world_base = (0.0, 0.0, 0.0)

        self._node.create_subscription(
            LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data
        )
        self._node.create_subscription(
            Odometry, '/odom', self._odom_cb, qos_profile_sensor_data
        )

    def _scan_cb(self, msg: LaserScan) -> None:
        self._latest_scan = msg
        self._scan_seq += 1
        self._last_scan_wall = time.monotonic()

    def _odom_cb(self, msg: Odometry) -> None:
        self._latest_odom = msg
        self._odom_seq += 1
        self._last_odom_wall = time.monotonic()

    @property
    def scan_seq(self) -> int:
        return self._scan_seq

    @property
    def odom_seq(self) -> int:
        return self._odom_seq

    def set_pose_baseline(self, spawn_x: float, spawn_y: float, spawn_yaw: float) -> None:
        """Bind current raw /odom reading to the known world spawn pose."""
        if self._latest_odom is not None:
            p = self._latest_odom.pose.pose.position
            yaw = yaw_from_quaternion(self._latest_odom.pose.pose.orientation)
            self._raw_base = (float(p.x), float(p.y), float(yaw))
        else:
            self._raw_base = (0.0, 0.0, 0.0)
        self._world_base = (float(spawn_x), float(spawn_y), float(spawn_yaw))

    def wait_for_fresh_data(
        self,
        min_scan_seq: Optional[int] = None,
        min_odom_seq: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ) -> bool:
        """Spin until new /scan and /odom messages arrive or timeout expires."""
        import rclpy

        target_scan = (self._scan_seq + 1) if min_scan_seq is None else min_scan_seq
        target_odom = (self._odom_seq + 1) if min_odom_seq is None else min_odom_seq
        limit = self._timeout_sec if timeout_sec is None else timeout_sec
        deadline = time.monotonic() + limit

        while time.monotonic() < deadline:
            if self._scan_seq >= target_scan and self._odom_seq >= target_odom:
                return True
            rclpy.spin_once(self._node, timeout_sec=0.02)
        return self._scan_seq >= target_scan and self._odom_seq >= target_odom

    def _is_fresh(self) -> bool:
        if self._last_scan_wall is None or self._last_odom_wall is None:
            return False
        now = time.monotonic()
        return (
            (now - self._last_scan_wall) <= self._timeout_sec
            and (now - self._last_odom_wall) <= self._timeout_sec
        )

    def _extract_world_pose(self) -> Tuple[float, float, float, float, float, float]:
        if self._latest_odom is None:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        p = self._latest_odom.pose.pose.position
        raw_yaw = yaw_from_quaternion(self._latest_odom.pose.pose.orientation)
        dx = float(p.x) - self._raw_base[0]
        dy = float(p.y) - self._raw_base[1]
        dpsi = self._world_base[2] - self._raw_base[2]

        cos_p = math.cos(dpsi)
        sin_p = math.sin(dpsi)
        wx = self._world_base[0] + cos_p * dx - sin_p * dy
        wy = self._world_base[1] + sin_p * dx + cos_p * dy
        wyaw = normalize_angle(self._world_base[2] + (raw_yaw - self._raw_base[2]))

        tw = self._latest_odom.twist.twist
        stamp = self._latest_odom.header.stamp
        sim_t = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        return wx, wy, wyaw, float(tw.linear.x), float(tw.angular.z), sim_t

    def _process_scan_regions(self) -> Tuple[float, float, float, float, float]:
        if self._latest_scan is None or len(self._latest_scan.ranges) == 0:
            return (
                self._max_range,
                self._max_range,
                self._max_range,
                self._max_range,
                self._max_range,
            )

        scan = self._latest_scan
        ranges = np.asarray(scan.ranges, dtype=np.float64)
        n = ranges.shape[0]
        angles_deg = np.degrees(
            np.array(
                [normalize_angle(scan.angle_min + i * scan.angle_increment) for i in range(n)],
                dtype=np.float64,
            )
        )

        # Replace NaN, +inf, -inf, or below-min readings safely
        valid_mask = np.isfinite(ranges) & (ranges >= self._min_valid) & (ranges <= self._max_range)
        clean_ranges = np.where(valid_mask, ranges, self._max_range)
        overall_min = float(np.min(clean_ranges)) if np.any(valid_mask) else self._max_range

        def _region_min(deg_bounds: Tuple[float, float]) -> float:
            lo, hi = deg_bounds
            mask = (angles_deg >= lo) & (angles_deg <= hi) & valid_mask
            if not np.any(mask):
                return self._max_range
            return float(np.min(ranges[mask]))

        left_min = _region_min(self._left_deg)
        front_min = _region_min(self._front_deg)
        right_min = _region_min(self._right_deg)
        back_mask = (np.abs(angles_deg) > self._back_abs_min) & valid_mask
        back_min = float(np.min(ranges[back_mask])) if np.any(back_mask) else self._max_range
        return left_min, front_min, right_min, back_min, overall_min

    def get_observation(self) -> Observation:
        """Return latest sanitized Observation; sets is_valid=False if stale or missing."""
        left_d, front_d, right_d, back_d, min_d = self._process_scan_regions()
        wx, wy, wyaw, vx, wz, sim_t = self._extract_world_pose()
        return Observation(
            left_dist=left_d,
            front_dist=front_d,
            right_dist=right_d,
            back_dist=back_d,
            min_dist=min_d,
            robot_x=wx,
            robot_y=wy,
            robot_yaw=wyaw,
            linear_vel=vx,
            angular_vel=wz,
            sim_time_sec=sim_t,
            is_valid=self._is_fresh(),
        )

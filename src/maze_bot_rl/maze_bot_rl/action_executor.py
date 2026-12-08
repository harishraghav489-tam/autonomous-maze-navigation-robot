import math
import time
from typing import Dict

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node

from maze_bot_rl.sensor_processing import SensorProcessor, normalize_angle


class ActionExecutor:
    """Executes discrete RL actions via /cmd_vel using closed-loop odom & timeouts."""

    ACTION_NAMES = {
        0: 'FORWARD',
        1: 'SLIGHT_LEFT',
        2: 'SLIGHT_RIGHT',
        3: 'ROTATE_180',
    }

    def __init__(
        self,
        node: Node,
        sensor_processor: SensorProcessor,
        action_cfg: Dict,
        collision_distance_m: float = 0.24,
    ) -> None:
        self._node = node
        self._sensors = sensor_processor
        self._cmd_pub = node.create_publisher(Twist, '/cmd_vel', 10)

        self._fwd_dist = float(action_cfg.get('forward_distance_m', 0.45))
        self._fwd_vel = float(action_cfg.get('forward_linear_vel', 0.35))
        self._fwd_timeout = float(action_cfg.get('forward_timeout_sec', 3.0))

        self._turn_angle = float(action_cfg.get('turn_angle_rad', math.pi / 4.0))
        self._turn_arc_vel = float(action_cfg.get('turn_arc_linear_vel', 0.12))
        self._turn_180_angle = float(action_cfg.get('turn_180_angle_rad', math.pi))
        self._ang_vel = float(action_cfg.get('angular_vel', 1.10))
        self._turn_timeout = float(action_cfg.get('turn_timeout_sec', 4.5))

        self._ang_tol = float(action_cfg.get('angle_tolerance_rad', 0.08))
        self._dist_tol = float(action_cfg.get('distance_tolerance_m', 0.03))
        self._dt = 1.0 / float(action_cfg.get('control_rate_hz', 20.0))
        self._collision_dist = float(collision_distance_m)

    def stop(self) -> None:
        """Publish zero velocity to stop the robot safely."""
        zero = Twist()
        for _ in range(3):
            self._cmd_pub.publish(zero)
            rclpy.spin_once(self._node, timeout_sec=0.01)

    def execute(self, action: int) -> bool:
        """Execute discrete action (0..3). Returns True if completed, False on timeout/collision."""
        if action not in self.ACTION_NAMES:
            raise ValueError(f'Invalid action {action}. Valid actions: {list(self.ACTION_NAMES.keys())}')

        try:
            if action == 0:
                return self._move_forward()
            if action == 1:
                return self._rotate_by(self._turn_angle, arc_linear_vel=self._turn_arc_vel)
            if action == 2:
                return self._rotate_by(-self._turn_angle, arc_linear_vel=self._turn_arc_vel)
            return self._rotate_by(self._turn_180_angle, arc_linear_vel=0.0)
        finally:
            self.stop()

    def _move_forward(self) -> bool:
        start_obs = self._sensors.get_observation()
        if not start_obs.is_valid:
            return False
        if start_obs.min_dist <= self._collision_dist:
            return False

        start_x, start_y = start_obs.robot_x, start_obs.robot_y
        start_sim_t = start_obs.sim_time_sec
        wall_deadline = time.monotonic() + (self._fwd_timeout * 2.0 + 2.0)

        cmd = Twist()
        cmd.linear.x = self._fwd_vel

        while time.monotonic() < wall_deadline:
            self._cmd_pub.publish(cmd)
            rclpy.spin_once(self._node, timeout_sec=self._dt)
            obs = self._sensors.get_observation()
            if not obs.is_valid:
                return False

            traveled = math.hypot(obs.robot_x - start_x, obs.robot_y - start_y)
            if traveled >= (self._fwd_dist - self._dist_tol):
                return True
            if obs.min_dist <= self._collision_dist or obs.front_dist <= (self._collision_dist + 0.06):
                return False
            if (obs.sim_time_sec - start_sim_t) >= self._fwd_timeout:
                return False
        return False

    def _rotate_by(self, delta_rad: float, arc_linear_vel: float = 0.0) -> bool:
        start_obs = self._sensors.get_observation()
        if not start_obs.is_valid:
            return False

        target_yaw = normalize_angle(start_obs.robot_yaw + delta_rad)
        start_sim_t = start_obs.sim_time_sec
        wall_deadline = time.monotonic() + (self._turn_timeout * 2.0 + 2.0)

        cmd = Twist()
        while time.monotonic() < wall_deadline:
            obs = self._sensors.get_observation()
            if not obs.is_valid:
                return False

            err = normalize_angle(target_yaw - obs.robot_yaw)
            if abs(err) <= self._ang_tol:
                return True

            # Only apply forward arc if front/overall clearance is safe
            safe_for_arc = (
                arc_linear_vel > 0.0
                and obs.min_dist > (self._collision_dist + 0.08)
                and obs.front_dist > (self._collision_dist + 0.14)
            )
            cmd.linear.x = arc_linear_vel if safe_for_arc else 0.0
            speed = min(self._ang_vel, max(0.35, 1.8 * abs(err)))
            cmd.angular.z = speed if err > 0.0 else -speed
            self._cmd_pub.publish(cmd)
            rclpy.spin_once(self._node, timeout_sec=self._dt)

            if (obs.sim_time_sec - start_sim_t) >= self._turn_timeout:
                return False
        return False

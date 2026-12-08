import math
import time
from typing import Tuple

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from ros_gz_interfaces.srv import ControlWorld, SetEntityPose

from maze_bot_rl.sensor_processing import SensorProcessor


class SimulationReset:
    """Handles Gazebo world model reset, robot pose placement, and sensor flush."""

    def __init__(
        self,
        node: Node,
        sensor_processor: SensorProcessor,
        gz_world_name: str,
        robot_name: str,
    ) -> None:
        self._node = node
        self._sensors = sensor_processor
        self._world_name = gz_world_name
        self._robot_name = robot_name

        self._cmd_pub = node.create_publisher(Twist, '/cmd_vel', 10)
        self._control_cli = node.create_client(
            ControlWorld, f'/world/{gz_world_name}/control'
        )
        self._pose_cli = node.create_client(
            SetEntityPose, f'/world/{gz_world_name}/set_pose'
        )

    def _stop_motion(self) -> None:
        zero = Twist()
        for _ in range(5):
            self._cmd_pub.publish(zero)
            rclpy.spin_once(self._node, timeout_sec=0.02)

    def reset_world(
        self, spawn_x: float, spawn_y: float, spawn_z: float, spawn_yaw: float
    ) -> Tuple[bool, str]:
        """Reset robot dynamics and pose, flush stale sensors, and bind odom baseline."""
        self._stop_motion()

        if not self._control_cli.wait_for_service(timeout_sec=5.0):
            return False, f'Control service /world/{self._world_name}/control unavailable'

        ctrl_ok = False
        for attempt in range(3):
            ctrl_req = ControlWorld.Request()
            ctrl_req.world_control.reset.model_only = True
            ctrl_req.world_control.pause = False
            fut = self._control_cli.call_async(ctrl_req)
            rclpy.spin_until_future_complete(self._node, fut, timeout_sec=8.0)
            if fut.done() and fut.result() is not None and fut.result().success:
                ctrl_ok = True
                break
            time.sleep(1.0)
        if not ctrl_ok:
            return False, 'ControlWorld reset.model_only failed after 3 attempts'

        if self._pose_cli.wait_for_service(timeout_sec=3.0):
            pose_req = SetEntityPose.Request()
            pose_req.entity.name = self._robot_name
            pose_req.pose.position.x = float(spawn_x)
            pose_req.pose.position.y = float(spawn_y)
            pose_req.pose.position.z = float(spawn_z)
            pose_req.pose.orientation.z = math.sin(spawn_yaw / 2.0)
            pose_req.pose.orientation.w = math.cos(spawn_yaw / 2.0)
            pfut = self._pose_cli.call_async(pose_req)
            rclpy.spin_until_future_complete(self._node, pfut, timeout_sec=3.0)

        self._stop_motion()

        # Flush any in-flight pre-teleport /scan (10 Hz) and /odom (30 Hz) messages
        ok = self._sensors.wait_for_fresh_data(
            min_scan_seq=self._sensors.scan_seq + 3,
            min_odom_seq=self._sensors.odom_seq + 5,
            timeout_sec=5.0,
        )
        if not ok:
            return False, 'Timed out waiting for fresh /scan and /odom after reset'

        self._sensors.set_pose_baseline(spawn_x, spawn_y, spawn_yaw)
        return True, 'Reset OK'

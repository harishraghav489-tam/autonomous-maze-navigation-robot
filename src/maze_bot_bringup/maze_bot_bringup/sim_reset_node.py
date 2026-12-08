import math
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from ros_gz_interfaces.srv import ControlWorld, SetEntityPose
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Trigger


class SimResetNode(Node):
    """Resets Gazebo simulation cleanly, stops motion, and flushes stale sensor state."""

    def __init__(self) -> None:
        super().__init__('sim_reset_node')
        self.declare_parameter('gz_world_name', 'simple_maze')
        self.declare_parameter('robot_name', 'maze_bot')
        self.declare_parameter('spawn_x', -3.5)
        self.declare_parameter('spawn_y', -3.5)
        self.declare_parameter('spawn_z', 0.05)
        self.declare_parameter('spawn_yaw', 0.0)
        self.declare_parameter('once', False)

        self._world_name = str(self.get_parameter('gz_world_name').value)
        self._robot_name = str(self.get_parameter('robot_name').value)
        self._spawn_x = float(self.get_parameter('spawn_x').value)
        self._spawn_y = float(self.get_parameter('spawn_y').value)
        self._spawn_z = float(self.get_parameter('spawn_z').value)
        self._spawn_yaw = float(self.get_parameter('spawn_yaw').value)

        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self._control_cli = self.create_client(
            ControlWorld, f'/world/{self._world_name}/control'
        )
        self._pose_cli = self.create_client(
            SetEntityPose, f'/world/{self._world_name}/set_pose'
        )

        self._odom_seq = 0
        self._scan_seq = 0
        self._latest_odom = None

        self.create_subscription(
            Odometry, '/odom', self._odom_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data
        )

        self.create_service(Trigger, '/maze_bot/reset_simulation', self._handle_reset)
        self.get_logger().info(
            f'SimResetNode ready for world "{self._world_name}" on /maze_bot/reset_simulation.'
        )

    def _odom_cb(self, msg: Odometry) -> None:
        self._odom_seq += 1
        self._latest_odom = msg

    def _scan_cb(self, msg: LaserScan) -> None:
        self._scan_seq += 1

    def _stop_motion(self) -> None:
        zero = Twist()
        for _ in range(5):
            self._cmd_pub.publish(zero)
            rclpy.spin_once(self, timeout_sec=0.02)

    def perform_reset(self) -> tuple[bool, str]:
        self._stop_motion()

        if not self._control_cli.wait_for_service(timeout_sec=5.0):
            return False, f'Control service /world/{self._world_name}/control unavailable'

        # Reset model dynamics without rewinding /clock or despawning dynamic entities
        ctrl_req = ControlWorld.Request()
        ctrl_req.world_control.reset.model_only = True
        ctrl_req.world_control.pause = False

        fut = self._control_cli.call_async(ctrl_req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        if not fut.done() or fut.result() is None or not fut.result().success:
            return False, 'ControlWorld reset.model_only call failed'

        # Explicitly set robot pose to configured spawn coordinates
        if self._pose_cli.wait_for_service(timeout_sec=2.0):
            pose_req = SetEntityPose.Request()
            pose_req.entity.name = self._robot_name
            pose_req.pose.position.x = self._spawn_x
            pose_req.pose.position.y = self._spawn_y
            pose_req.pose.position.z = self._spawn_z
            pose_req.pose.orientation.z = math.sin(self._spawn_yaw / 2.0)
            pose_req.pose.orientation.w = math.cos(self._spawn_yaw / 2.0)
            pfut = self._pose_cli.call_async(pose_req)
            rclpy.spin_until_future_complete(self, pfut, timeout_sec=3.0)

        self._stop_motion()

        # Clear stale observations by waiting for new /odom and /scan messages
        odom_mark = self._odom_seq
        scan_mark = self._scan_seq
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self._odom_seq > odom_mark + 1 and self._scan_seq > scan_mark:
                p = self._latest_odom.pose.pose.position
                return True, f'Reset OK. Fresh odom=({p.x:.3f}, {p.y:.3f})'

        return False, 'Reset executed, but timed out waiting for fresh /odom and /scan'

    def _handle_reset(self, request, response):
        ok, msg = self.perform_reset()
        response.success = ok
        response.message = msg
        return response


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SimResetNode()
    try:
        if bool(node.get_parameter('once').value):
            ok, msg = node.perform_reset()
            node.get_logger().info(f'Reset once result: success={ok}, msg="{msg}"')
        else:
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

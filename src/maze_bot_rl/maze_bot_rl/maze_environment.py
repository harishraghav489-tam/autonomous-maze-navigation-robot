import math
import os
from typing import Dict, Optional, Set, Tuple

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
import yaml

from maze_bot_rl.action_executor import ActionExecutor
from maze_bot_rl.reward_function import RewardConfig, RewardFunction
from maze_bot_rl.sensor_processing import Observation, SensorProcessor
from maze_bot_rl.simulation_reset import SimulationReset
from maze_bot_rl.state_encoder import StateEncoder, StateEncoderConfig


def load_environment_config(config_path: Optional[str] = None) -> Dict:
    """Load environment_config.yaml from explicit path or package share."""
    if config_path is None:
        pkg_share = get_package_share_directory('maze_bot_rl')
        config_path = os.path.join(pkg_share, 'config', 'environment_config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


class MazeEnvironment:
    """Gymnasium-style ROS2-Gazebo reinforcement learning environment."""

    def __init__(
        self,
        config_path: Optional[str] = None,
        node_name: str = 'maze_rl_env',
        use_sim_time: bool = True,
    ) -> None:
        self.cfg = load_environment_config(config_path)

        if not rclpy.ok():
            rclpy.init()
        self._node: Node = rclpy.create_node(
            node_name,
            parameter_overrides=[
                rclpy.parameter.Parameter(
                    'use_sim_time', rclpy.Parameter.Type.BOOL, use_sim_time
                )
            ],
        )

        world_cfg = self.cfg['world']
        self._spawn_x = float(world_cfg['spawn_x'])
        self._spawn_y = float(world_cfg['spawn_y'])
        self._spawn_z = float(world_cfg['spawn_z'])
        self._spawn_yaw = float(world_cfg['spawn_yaw'])
        self._goal_x = float(world_cfg['goal_x'])
        self._goal_y = float(world_cfg['goal_y'])

        ep_cfg = self.cfg['episode']
        self._max_steps = int(ep_cfg['max_steps'])
        self._ep_timeout_sec = float(ep_cfg['episode_timeout_sec'])
        self._goal_tol = float(ep_cfg['goal_tolerance_m'])
        self._collision_dist = float(ep_cfg['collision_distance_m'])
        self._revisit_cell = float(ep_cfg.get('revisit_cell_size_m', 0.5))

        self.sensors = SensorProcessor(self._node, self.cfg['sensor'])
        self.encoder = StateEncoder(
            StateEncoderConfig.from_dict(self.cfg['state_encoder']),
            goal_xy=(self._goal_x, self._goal_y),
        )
        self.reward_fn = RewardFunction(RewardConfig.from_dict(self.cfg['reward']))
        self.actions = ActionExecutor(
            self._node,
            self.sensors,
            self.cfg['actions'],
            collision_distance_m=self._collision_dist,
        )
        self.sim_reset = SimulationReset(
            self._node,
            self.sensors,
            gz_world_name=str(world_cfg['gz_world_name']),
            robot_name=str(world_cfg['robot_name']),
        )

        self.num_actions = len(ActionExecutor.ACTION_NAMES)
        self.num_states = self.encoder.num_states

        self._step_count = 0
        self._ep_start_sim_t = 0.0
        self._prev_goal_dist = 0.0
        self._visited_cells: Set[Tuple[int, int]] = set()
        self._revisit_count = 0

    def get_observation(self) -> Observation:
        """Return latest sanitized Observation from ROS2 sensors."""
        return self.sensors.get_observation()

    def get_state(self, obs: Optional[Observation] = None) -> int:
        """Encode current (or given) observation into discrete integer state ID."""
        if obs is None:
            obs = self.get_observation()
        return self.encoder.encode(obs)

    def calculate_reward(
        self,
        prev_goal_dist: float,
        curr_goal_dist: float,
        goal_reached: bool,
        collision: bool,
        min_lidar_dist: float = 10.0,
    ) -> float:
        """Compute transition reward via configured RewardFunction."""
        return self.reward_fn.calculate(
            prev_goal_dist, curr_goal_dist, goal_reached, collision, min_lidar_dist
        )

    def check_termination(
        self, obs: Observation, step_count: int, elapsed_sim_sec: float
    ) -> Tuple[bool, bool, str]:
        """Distinguish true terminal states from time/step-limit truncation."""
        if not obs.is_valid:
            return False, True, 'sensor_timeout'

        goal_dist = math.hypot(self._goal_x - obs.robot_x, self._goal_y - obs.robot_y)
        if goal_dist <= self._goal_tol:
            return True, False, 'goal_reached'
        if obs.min_dist <= self._collision_dist:
            return True, False, 'collision'
        if step_count >= self._max_steps:
            return False, True, 'max_steps'
        if elapsed_sim_sec >= self._ep_timeout_sec:
            return False, True, 'safety_timeout'
        return False, False, 'running'

    def _track_revisit(self, obs: Observation) -> None:
        cell = (
            int(math.floor(obs.robot_x / self._revisit_cell)),
            int(math.floor(obs.robot_y / self._revisit_cell)),
        )
        if cell in self._visited_cells:
            self._revisit_count += 1
        else:
            self._visited_cells.add(cell)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[int, Dict]:
        """Reset simulation, clear episode stats, wait for fresh data, return (state, info)."""
        _ = seed
        sx = float(options.get('spawn_x', self._spawn_x)) if options else self._spawn_x
        sy = float(options.get('spawn_y', self._spawn_y)) if options else self._spawn_y
        syaw = float(options.get('spawn_yaw', self._spawn_yaw)) if options else self._spawn_yaw

        ok, msg = self.sim_reset.reset_world(sx, sy, self._spawn_z, syaw)
        if not ok:
            raise RuntimeError(f'Simulation reset failed: {msg}')

        obs = self.get_observation()
        self._step_count = 0
        self._ep_start_sim_t = obs.sim_time_sec
        self._prev_goal_dist = math.hypot(self._goal_x - obs.robot_x, self._goal_y - obs.robot_y)
        self._visited_cells.clear()
        self._revisit_count = 0
        self._track_revisit(obs)

        state = self.get_state(obs)
        info = {
            'pose': (obs.robot_x, obs.robot_y, obs.robot_yaw),
            'goal_dist': self._prev_goal_dist,
            'min_lidar': obs.min_dist,
            'revisits': 0,
            'reset_msg': msg,
        }
        return state, info

    def step(self, action: int) -> Tuple[int, float, bool, bool, Dict]:
        """Execute discrete action, wait for fresh observation, compute reward & termination."""
        self.actions.execute(action)
        self.sensors.wait_for_fresh_data(
            min_scan_seq=self.sensors.scan_seq + 1,
            min_odom_seq=self.sensors.odom_seq + 1,
            timeout_sec=2.0,
        )

        obs = self.get_observation()
        self._step_count += 1
        elapsed = max(0.0, obs.sim_time_sec - self._ep_start_sim_t)
        curr_goal_dist = math.hypot(self._goal_x - obs.robot_x, self._goal_y - obs.robot_y)
        self._track_revisit(obs)

        terminated, truncated, reason = self.check_termination(
            obs, self._step_count, elapsed
        )
        goal_reached = reason == 'goal_reached'
        collision = reason == 'collision'

        reward = self.calculate_reward(
            self._prev_goal_dist, curr_goal_dist, goal_reached, collision, obs.min_dist
        )
        self._prev_goal_dist = curr_goal_dist

        next_state = self.get_state(obs)
        info = {
            'step': self._step_count,
            'elapsed_sim_sec': elapsed,
            'pose': (obs.robot_x, obs.robot_y, obs.robot_yaw),
            'goal_dist': curr_goal_dist,
            'min_lidar': obs.min_dist,
            'reason': reason,
            'revisits': self._revisit_count,
            'unique_cells': len(self._visited_cells),
        }
        return next_state, reward, terminated, truncated, info

    def close(self) -> None:
        """Stop the robot and release ROS2 resources."""
        try:
            self.actions.stop()
        finally:
            self._node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

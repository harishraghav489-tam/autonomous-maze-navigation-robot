from dataclasses import dataclass
import math
from typing import Dict, List, Tuple

from maze_bot_rl.sensor_processing import Observation, normalize_angle


@dataclass
class StateEncoderConfig:
    """Configuration for discrete state encoding."""

    state_mode: str = 'sensor'
    lidar_near_threshold: float = 0.55
    lidar_medium_threshold: float = 1.30
    goal_distance_bins: Tuple[float, ...] = (0.60, 1.50, 3.00, 5.50)
    num_heading_bins: int = 8
    grid_cell_size: float = 1.0
    grid_x_min: float = -6.0
    grid_x_max: float = 6.0
    grid_y_min: float = -6.0
    grid_y_max: float = 6.0

    @classmethod
    def from_dict(cls, cfg: Dict) -> 'StateEncoderConfig':
        bins = cfg.get('goal_distance_bins', [0.60, 1.50, 3.00, 5.50])
        return cls(
            state_mode=str(cfg.get('state_mode', 'sensor')),
            lidar_near_threshold=float(cfg.get('lidar_near_threshold', 0.55)),
            lidar_medium_threshold=float(cfg.get('lidar_medium_threshold', 1.30)),
            goal_distance_bins=tuple(float(b) for b in bins),
            num_heading_bins=int(cfg.get('num_heading_bins', 8)),
            grid_cell_size=float(cfg.get('grid_cell_size', 1.0)),
            grid_x_min=float(cfg.get('grid_x_min', -6.0)),
            grid_x_max=float(cfg.get('grid_x_max', 6.0)),
            grid_y_min=float(cfg.get('grid_y_min', -6.0)),
            grid_y_max=float(cfg.get('grid_y_max', 6.0)),
        )


class StateEncoder:
    """Deterministic discrete state encoder supporting sensor-based and pose-grid modes."""

    def __init__(self, config: StateEncoderConfig, goal_xy: Tuple[float, float]) -> None:
        self._cfg = config
        self._goal_x, self._goal_y = float(goal_xy[0]), float(goal_xy[1])

        self._nx = max(
            1, int(math.ceil((config.grid_x_max - config.grid_x_min) / config.grid_cell_size))
        )
        self._ny = max(
            1, int(math.ceil((config.grid_y_max - config.grid_y_min) / config.grid_cell_size))
        )

    @property
    def num_states(self) -> int:
        if self._cfg.state_mode == 'pose_grid':
            return self._nx * self._ny * self._cfg.num_heading_bins
        num_dist_bins = len(self._cfg.goal_distance_bins) + 1
        return 3 * 3 * 3 * 3 * self._cfg.num_heading_bins * num_dist_bins

    def discretize_lidar(self, distance: float) -> int:
        """Map distance to 0=Near, 1=Medium, 2=Far."""
        if not math.isfinite(distance):
            return 2
        if distance < self._cfg.lidar_near_threshold:
            return 0
        if distance < self._cfg.lidar_medium_threshold:
            return 1
        return 2

    def compute_goal_polar(self, robot_x: float, robot_y: float, robot_yaw: float) -> Tuple[float, float]:
        """Return (euclidean_distance, relative_heading_rad in [-pi, pi))."""
        dx = self._goal_x - robot_x
        dy = self._goal_y - robot_y
        dist = math.hypot(dx, dy)
        goal_angle = math.atan2(dy, dx)
        rel_heading = normalize_angle(goal_angle - robot_yaw)
        return dist, rel_heading

    def discretize_heading(self, angle_rad: float) -> int:
        """Discretize angle in [-pi, pi) into num_heading_bins categories."""
        wrapped = normalize_angle(angle_rad)
        shifted = wrapped + math.pi  # [0, 2*pi)
        bin_width = (2.0 * math.pi) / self._cfg.num_heading_bins
        idx = int(shifted / bin_width)
        return min(max(idx, 0), self._cfg.num_heading_bins - 1)

    def discretize_goal_distance(self, dist: float) -> int:
        """Discretize Euclidean goal distance into len(bins)+1 categories."""
        for i, thresh in enumerate(self._cfg.goal_distance_bins):
            if dist < thresh:
                return i
        return len(self._cfg.goal_distance_bins)

    def encode_tuple(self, obs: Observation) -> Tuple[int, ...]:
        """Return deterministic discrete state tuple."""
        if self._cfg.state_mode == 'pose_grid':
            gx = int((obs.robot_x - self._cfg.grid_x_min) / self._cfg.grid_cell_size)
            gy = int((obs.robot_y - self._cfg.grid_y_min) / self._cfg.grid_cell_size)
            gx = min(max(gx, 0), self._nx - 1)
            gy = min(max(gy, 0), self._ny - 1)
            yaw_bin = self.discretize_heading(obs.robot_yaw)
            return (gx, gy, yaw_bin)

        l_bin = self.discretize_lidar(obs.left_dist)
        f_bin = self.discretize_lidar(obs.front_dist)
        r_bin = self.discretize_lidar(obs.right_dist)
        b_bin = self.discretize_lidar(obs.back_dist)
        dist, rel_heading = self.compute_goal_polar(obs.robot_x, obs.robot_y, obs.robot_yaw)
        h_bin = self.discretize_heading(rel_heading)
        d_bin = self.discretize_goal_distance(dist)
        return (l_bin, f_bin, r_bin, b_bin, h_bin, d_bin)

    def encode(self, obs: Observation) -> int:
        """Return unique integer state ID for tabular Q-Learning."""
        t = self.encode_tuple(obs)
        if self._cfg.state_mode == 'pose_grid':
            gx, gy, yaw_bin = t
            return ((gx * self._ny) + gy) * self._cfg.num_heading_bins + yaw_bin

        l_bin, f_bin, r_bin, b_bin, h_bin, d_bin = t
        num_d = len(self._cfg.goal_distance_bins) + 1
        num_h = self._cfg.num_heading_bins
        lidar_idx = ((l_bin * 3 + f_bin) * 3 + r_bin) * 3 + b_bin
        return ((lidar_idx * num_h + h_bin) * num_d) + d_bin

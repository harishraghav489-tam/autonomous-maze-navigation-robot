from dataclasses import dataclass
from typing import Dict


@dataclass
class RewardConfig:
    """Configurable reward and potential-based shaping parameters."""

    goal_reward: float = 100.0
    collision_penalty: float = -100.0
    step_penalty: float = -1.0
    near_wall_distance_m: float = 0.38
    near_wall_penalty: float = -1.5
    shaping_gamma: float = 0.99
    shaping_scale: float = 5.0
    shaping_max_abs: float = 2.5

    @classmethod
    def from_dict(cls, cfg: Dict) -> 'RewardConfig':
        return cls(
            goal_reward=float(cfg.get('goal_reward', 100.0)),
            collision_penalty=float(cfg.get('collision_penalty', -100.0)),
            step_penalty=float(cfg.get('step_penalty', -1.0)),
            near_wall_distance_m=float(cfg.get('near_wall_distance_m', 0.38)),
            near_wall_penalty=float(cfg.get('near_wall_penalty', -1.5)),
            shaping_gamma=float(cfg.get('shaping_gamma', 0.99)),
            shaping_scale=float(cfg.get('shaping_scale', 5.0)),
            shaping_max_abs=float(cfg.get('shaping_max_abs', 2.5)),
        )


class RewardFunction:
    """Computes step rewards with bounded potential-based goal shaping."""

    def __init__(self, config: RewardConfig) -> None:
        self._cfg = config

    def potential(self, goal_distance: float) -> float:
        return -self._cfg.shaping_scale * goal_distance

    def calculate(
        self,
        prev_goal_dist: float,
        curr_goal_dist: float,
        goal_reached: bool,
        collision: bool,
        min_lidar_dist: float = 10.0,
    ) -> float:
        """Return scalar reward for a single environment transition."""
        if goal_reached:
            return self._cfg.goal_reward
        if collision:
            return self._cfg.collision_penalty

        raw_shaping = (
            self._cfg.shaping_gamma * self.potential(curr_goal_dist)
            - self.potential(prev_goal_dist)
        )
        bounded_shaping = max(
            -self._cfg.shaping_max_abs, min(self._cfg.shaping_max_abs, raw_shaping)
        )
        wall_pen = (
            self._cfg.near_wall_penalty
            if min_lidar_dist < self._cfg.near_wall_distance_m
            else 0.0
        )
        return self._cfg.step_penalty + bounded_shaping + wall_pen

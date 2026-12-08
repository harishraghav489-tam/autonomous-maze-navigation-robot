import math
import unittest

from maze_bot_rl.maze_environment import MazeEnvironment
from maze_bot_rl.reward_function import RewardConfig, RewardFunction
from maze_bot_rl.sensor_processing import Observation, normalize_angle
from maze_bot_rl.state_encoder import StateEncoder, StateEncoderConfig


def _obs(
    left=2.0,
    front=2.0,
    right=2.0,
    back=2.0,
    min_d=2.0,
    x=0.0,
    y=0.0,
    yaw=0.0,
    is_valid=True,
) -> Observation:
    return Observation(
        left_dist=left,
        front_dist=front,
        right_dist=right,
        back_dist=back,
        min_dist=min_d,
        robot_x=x,
        robot_y=y,
        robot_yaw=yaw,
        linear_vel=0.0,
        angular_vel=0.0,
        sim_time_sec=1.0,
        is_valid=is_valid,
    )


class TestRLEnvironmentUnit(unittest.TestCase):
    def test_normalize_angle(self):
        self.assertAlmostEqual(normalize_angle(0.0), 0.0, places=6)
        self.assertAlmostEqual(normalize_angle(2.0 * math.pi), 0.0, places=6)
        self.assertAlmostEqual(normalize_angle(3.0 * math.pi), -math.pi, places=6)
        self.assertAlmostEqual(normalize_angle(-math.pi), -math.pi, places=6)
        self.assertAlmostEqual(normalize_angle(math.pi - 1e-4), math.pi - 1e-4, places=6)

    def test_sensor_state_encoding_determinism_and_bounds(self):
        cfg = StateEncoderConfig(state_mode='sensor')
        enc = StateEncoder(cfg, goal_xy=(3.5, 3.5))
        self.assertEqual(enc.num_states, 3 * 3 * 3 * 3 * 8 * 5)

        o1 = _obs(left=0.3, front=0.9, right=2.5, back=0.4, x=-3.5, y=-3.5, yaw=0.0)
        s1 = enc.encode(o1)
        s2 = enc.encode(o1)
        self.assertEqual(s1, s2)
        self.assertGreaterEqual(s1, 0)
        self.assertLess(s1, enc.num_states)

        t = enc.encode_tuple(o1)
        self.assertEqual(t[0], 0)  # Left Near (<0.55)
        self.assertEqual(t[1], 1)  # Front Medium (<1.30)
        self.assertEqual(t[2], 2)  # Right Far (>=1.30)
        self.assertEqual(t[3], 0)  # Back Near (<0.55)
        self.assertEqual(t[5], 4)  # Dist ~9.9m -> highest bin

        # Infinite / NaN LiDAR readings map safely to Far (2)
        o_inf = _obs(left=float('inf'), front=float('nan'), right=2.0, back=float('inf'))
        t_inf = enc.encode_tuple(o_inf)
        self.assertEqual(t_inf[:4], (2, 2, 2, 2))

    def test_pose_grid_state_encoding(self):
        cfg = StateEncoderConfig(state_mode='pose_grid', grid_cell_size=1.0)
        enc = StateEncoder(cfg, goal_xy=(3.5, 3.5))
        o_a = _obs(x=-3.5, y=-3.5, yaw=0.0)
        o_b = _obs(x=-3.2, y=-3.2, yaw=0.05)
        self.assertEqual(enc.encode(o_a), enc.encode(o_b))

        o_c = _obs(x=-1.5, y=-3.5, yaw=0.0)
        self.assertNotEqual(enc.encode(o_a), enc.encode(o_c))

    def test_reward_function(self):
        rf = RewardFunction(RewardConfig())
        self.assertEqual(rf.calculate(2.0, 0.2, goal_reached=True, collision=False), 100.0)
        self.assertEqual(rf.calculate(2.0, 2.0, goal_reached=False, collision=True), -100.0)

        # Progress toward goal gives positive shaping on top of -1 step penalty
        r_closer = rf.calculate(5.0, 4.5, goal_reached=False, collision=False)
        self.assertGreater(r_closer, -1.0)

        # Moving away is bounded and not excessively penalized
        r_away = rf.calculate(5.0, 6.0, goal_reached=False, collision=False)
        self.assertGreaterEqual(r_away, -1.0 - 2.5)
        self.assertLess(r_away, -1.0)

        # Dangerously close to obstacle triggers near_wall_penalty
        rf_danger = RewardFunction(
            RewardConfig(goal_reward=200.0, step_penalty=-0.1, near_wall_distance_m=0.40, near_wall_penalty=-10.0)
        )
        r_near = rf_danger.calculate(5.0, 5.0, goal_reached=False, collision=False, min_lidar_dist=0.35)
        self.assertLess(r_near, -9.0)

    def test_termination_and_truncation(self):
        # Create lightweight instance without ROS spin by testing check_termination directly
        env = object.__new__(MazeEnvironment)
        env._goal_x = 3.5
        env._goal_y = 3.5
        env._goal_tol = 0.45
        env._collision_dist = 0.24
        env._max_steps = 10
        env._ep_timeout_sec = 30.0

        # Goal reached -> terminated=True, truncated=False
        term, trunc, reason = env.check_termination(_obs(x=3.4, y=3.4, min_d=1.0), 3, 5.0)
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertEqual(reason, 'goal_reached')

        # Collision -> terminated=True, truncated=False
        term, trunc, reason = env.check_termination(_obs(x=0.0, y=0.0, min_d=0.20), 3, 5.0)
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertEqual(reason, 'collision')

        # Max steps -> terminated=False, truncated=True
        term, trunc, reason = env.check_termination(_obs(x=0.0, y=0.0, min_d=1.0), 10, 5.0)
        self.assertFalse(term)
        self.assertTrue(trunc)
        self.assertEqual(reason, 'max_steps')

        # Safety timeout -> terminated=False, truncated=True
        term, trunc, reason = env.check_termination(_obs(x=0.0, y=0.0, min_d=1.0), 2, 31.0)
        self.assertFalse(term)
        self.assertTrue(trunc)
        self.assertEqual(reason, 'safety_timeout')

        # Stale/invalid sensor -> terminated=False, truncated=True
        term, trunc, reason = env.check_termination(_obs(is_valid=False), 2, 5.0)
        self.assertFalse(term)
        self.assertTrue(trunc)
        self.assertEqual(reason, 'sensor_timeout')


if __name__ == '__main__':
    unittest.main()

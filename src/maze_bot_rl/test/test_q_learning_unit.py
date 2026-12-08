import tempfile
import unittest

import numpy as np

from maze_bot_rl.eval_node import load_readonly_q_table
from maze_bot_rl.q_learning_agent import QLearningAgent, QLearningConfig
from maze_bot_rl.stage0_grid_maze import run_stage0_validation


class TestQLearningUnit(unittest.TestCase):
    def test_bellman_update_non_terminal_vs_terminal(self):
        cfg = QLearningConfig(alpha=0.1, gamma=0.99, epsilon_start=0.0, seed=1)
        agent = QLearningAgent(num_states=4, num_actions=2, config=cfg)
        agent.q_table[1, 0] = 5.0
        agent.q_table[1, 1] = 10.0  # max Q(s_next) = 10.0

        # Non-terminal (or truncated) transition bootstraps from max Q(s_next)
        # Q(0,0) = 0 + 0.1 * (2.0 + 0.99 * 10.0 - 0) = 1.19
        agent.update(state=0, action=0, reward=2.0, next_state=1, terminated=False)
        self.assertAlmostEqual(agent.q_table[0, 0], 1.19, places=6)

        # Terminal transition MUST NOT bootstrap from next_state
        # Q(2,0) = 0 + 0.1 * (100.0 - 0) = 10.0
        agent.update(state=2, action=0, reward=100.0, next_state=1, terminated=True)
        self.assertAlmostEqual(agent.q_table[2, 0], 10.0, places=6)
        self.assertEqual(agent.visit_counts[0, 0], 1)
        self.assertEqual(agent.visit_counts[2, 0], 1)

    def test_tie_breaking_and_epsilon_decay(self):
        cfg = QLearningConfig(
            alpha=0.1, gamma=0.99, epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.5, seed=7
        )
        agent = QLearningAgent(num_states=2, num_actions=4, config=cfg)
        # Equal max Q-values on actions 1 and 3
        agent.q_table[0] = np.array([-1.0, 5.0, 0.0, 5.0])
        agent.epsilon = 0.0
        picks = {agent.select_action(0, greedy=False) for _ in range(30)}
        self.assertEqual(picks, {1, 3})

        agent.epsilon = 0.08
        agent.decay_epsilon()
        self.assertAlmostEqual(agent.epsilon, 0.05, places=6)  # Clamped at epsilon_min

    def test_checkpoint_save_load_compatibility(self):
        cfg = QLearningConfig(seed=3)
        agent = QLearningAgent(num_states=10, num_actions=4, config=cfg)
        agent.q_table[3, 2] = 42.5
        agent.epsilon = 0.37

        with tempfile.TemporaryDirectory() as tmpdir:
            agent.save_checkpoint(tmpdir, episode=12, metadata={'state_mode': 'sensor'})

            agent2 = QLearningAgent(num_states=10, num_actions=4, config=cfg)
            ep = agent2.load_checkpoint(tmpdir, expected_state_mode='sensor')
            self.assertEqual(ep, 12)
            self.assertAlmostEqual(agent2.epsilon, 0.37, places=6)
            self.assertAlmostEqual(agent2.q_table[3, 2], 42.5, places=6)

            with self.assertRaises(ValueError):
                agent2.load_checkpoint(tmpdir, expected_state_mode='pose_grid')

    def test_stage0_grid_maze_converges(self):
        res = run_stage0_validation(episodes=400, seed=42)
        self.assertGreaterEqual(res['last_50_success_rate'], 0.85)
        self.assertTrue(res['greedy_reached'])
        self.assertLessEqual(res['greedy_steps'], 12)

    def test_readonly_q_table_and_greedy_inference(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            q_path = f'{tmpdir}/q_table.npy'
            q = np.zeros((5, 4), dtype=np.float64)
            q[2, 3] = 77.0
            np.save(q_path, q)

            ro_q = load_readonly_q_table(q_path, (5, 4))
            self.assertFalse(ro_q.flags.writeable)
            with self.assertRaises(ValueError):
                ro_q[2, 3] = 0.0  # Must reject writes

            agent = QLearningAgent(
                5, 4, QLearningConfig(epsilon_start=0.0, epsilon_min=0.0, epsilon_decay=1.0)
            )
            agent.q_table = ro_q
            self.assertEqual(agent.select_action(2, greedy=True), 3)


if __name__ == '__main__':
    unittest.main()

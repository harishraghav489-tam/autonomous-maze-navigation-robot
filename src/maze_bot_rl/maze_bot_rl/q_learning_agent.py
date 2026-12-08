from dataclasses import asdict, dataclass
import json
import os
import random
from typing import Dict, Optional

import numpy as np


@dataclass
class QLearningConfig:
    """Hyperparameters for traditional tabular Q-Learning."""

    alpha: float = 0.1
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.999
    seed: int = 42

    @classmethod
    def from_dict(cls, cfg: Dict) -> 'QLearningConfig':
        return cls(
            alpha=float(cfg.get('alpha', 0.1)),
            gamma=float(cfg.get('gamma', 0.99)),
            epsilon_start=float(cfg.get('epsilon_start', 1.0)),
            epsilon_min=float(cfg.get('epsilon_min', 0.05)),
            epsilon_decay=float(cfg.get('epsilon_decay', 0.999)),
            seed=int(cfg.get('seed', 42)),
        )


class QLearningAgent:
    """Pure-Python + NumPy tabular Q-Learning agent (zero ROS2 dependencies)."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        config: Optional[QLearningConfig] = None,
    ) -> None:
        self.num_states = int(num_states)
        self.num_actions = int(num_actions)
        self.cfg = config if config is not None else QLearningConfig()

        self.q_table = np.zeros((self.num_states, self.num_actions), dtype=np.float64)
        self.visit_counts = np.zeros((self.num_states, self.num_actions), dtype=np.int64)
        self.epsilon = float(self.cfg.epsilon_start)
        self.rng = random.Random(self.cfg.seed)

    def select_action(self, state: int, greedy: bool = False) -> int:
        """Select action using epsilon-greedy policy with random tie-breaking."""
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.num_actions)

        q_vals = self.q_table[state]
        max_q = float(np.max(q_vals))
        best_actions = [
            idx for idx, val in enumerate(q_vals) if abs(float(val) - max_q) <= 1e-12
        ]
        if greedy:
            return best_actions[0]
        return self.rng.choice(best_actions)

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
    ) -> float:
        """Apply Bellman Q-Learning update; no bootstrapping on terminal transitions."""
        current_q = float(self.q_table[state, action])
        if terminated:
            target = float(reward)
        else:
            target = float(reward) + self.cfg.gamma * float(np.max(self.q_table[next_state]))
        td_error = target - current_q
        self.q_table[state, action] = current_q + self.cfg.alpha * td_error
        self.visit_counts[state, action] += 1
        return td_error

    def decay_epsilon(self) -> float:
        """Multiplicatively decay epsilon down to epsilon_min."""
        self.epsilon = max(self.cfg.epsilon_min, self.epsilon * self.cfg.epsilon_decay)
        return self.epsilon

    def save_checkpoint(
        self,
        ckpt_dir: str,
        episode: int,
        metadata: Optional[Dict] = None,
    ) -> None:
        """Persist Q-table, visit counts, epsilon, and compatibility metadata."""
        os.makedirs(ckpt_dir, exist_ok=True)
        np.save(os.path.join(ckpt_dir, 'q_table.npy'), self.q_table)
        np.save(os.path.join(ckpt_dir, 'visit_counts.npy'), self.visit_counts)
        state_payload = {
            'episode': int(episode),
            'epsilon': float(self.epsilon),
            'num_states': self.num_states,
            'num_actions': self.num_actions,
            'visited_states': int(np.sum(np.any(self.visit_counts > 0, axis=1))),
            'visited_sa_pairs': int(np.sum(self.visit_counts > 0)),
            'hyperparameters': asdict(self.cfg),
            'metadata': metadata or {},
        }
        with open(os.path.join(ckpt_dir, 'checkpoint_state.json'), 'w', encoding='utf-8') as f:
            json.dump(state_payload, f, indent=2)

    def load_checkpoint(
        self,
        ckpt_dir: str,
        expected_state_mode: Optional[str] = None,
    ) -> int:
        """Load Q-table and verify state/action compatibility. Returns last episode."""
        q_path = os.path.join(ckpt_dir, 'q_table.npy')
        meta_path = os.path.join(ckpt_dir, 'checkpoint_state.json')
        loaded_q = np.load(q_path)
        if loaded_q.shape != (self.num_states, self.num_actions):
            raise ValueError(
                f'Incompatible Q-table shape {loaded_q.shape}; '
                f'expected {(self.num_states, self.num_actions)}.'
            )

        last_ep = 0
        if os.path.exists(meta_path):
            with open(meta_path, 'r', encoding='utf-8') as f:
                payload = json.load(f)
            ckpt_mode = payload.get('metadata', {}).get('state_mode')
            if expected_state_mode and ckpt_mode and ckpt_mode != expected_state_mode:
                raise ValueError(
                    f'Incompatible state_mode "{ckpt_mode}" vs "{expected_state_mode}".'
                )
            self.epsilon = float(payload.get('epsilon', self.epsilon))
            last_ep = int(payload.get('episode', 0))

        self.q_table = loaded_q.astype(np.float64, copy=True)
        vc_path = os.path.join(ckpt_dir, 'visit_counts.npy')
        if os.path.exists(vc_path):
            loaded_vc = np.load(vc_path)
            if loaded_vc.shape == (self.num_states, self.num_actions):
                self.visit_counts = loaded_vc.astype(np.int64, copy=True)
        return last_ep

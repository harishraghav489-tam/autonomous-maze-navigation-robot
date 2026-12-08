from typing import Dict, Tuple

from maze_bot_rl.q_learning_agent import QLearningAgent, QLearningConfig


class GridMazeEnv:
    """Pure-Python 5x5 grid maze with walls and dead end for Stage 0 validation."""

    ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}  # N, S, W, E

    def __init__(self) -> None:
        self.rows = 5
        self.cols = 5
        self.start = (0, 0)
        self.goal = (4, 4)
        self.walls = {(1, 1), (1, 2), (1, 3), (3, 0), (3, 1), (3, 3)}
        self.pos = self.start
        self.steps = 0
        self.max_steps = 40

    @property
    def num_states(self) -> int:
        return self.rows * self.cols

    @property
    def num_actions(self) -> int:
        return 4

    def _encode(self, r: int, c: int) -> int:
        return r * self.cols + c

    def reset(self) -> int:
        self.pos = self.start
        self.steps = 0
        return self._encode(*self.pos)

    def step(self, action: int) -> Tuple[int, float, bool, bool]:
        self.steps += 1
        dr, dc = self.ACTIONS[action]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc

        # Hitting boundary or wall -> collision penalty & terminate
        if not (0 <= nr < self.rows and 0 <= nc < self.cols) or (nr, nc) in self.walls:
            return self._encode(*self.pos), -20.0, True, False

        self.pos = (nr, nc)
        if self.pos == self.goal:
            return self._encode(*self.pos), 100.0, True, False
        if self.steps >= self.max_steps:
            return self._encode(*self.pos), -1.0, False, True
        return self._encode(*self.pos), -1.0, False, False


def run_stage0_validation(episodes: int = 400, seed: int = 42) -> Dict:
    """Train QLearningAgent on the pure-Python grid maze and verify greedy policy."""
    env = GridMazeEnv()
    cfg = QLearningConfig(
        alpha=0.2,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.99,
        seed=seed,
    )
    agent = QLearningAgent(env.num_states, env.num_actions, cfg)

    recent_success = []
    for ep in range(1, episodes + 1):
        s = env.reset()
        done = False
        reached = False
        while not done:
            a = agent.select_action(s, greedy=False)
            ns, r, term, trunc = env.step(a)
            agent.update(s, a, r, ns, terminated=term)
            s = ns
            done = term or trunc
            if term and r > 0:
                reached = True
        agent.decay_epsilon()
        if ep > episodes - 50:
            recent_success.append(1 if reached else 0)

    # Greedy evaluation
    s = env.reset()
    greedy_steps = 0
    greedy_reached = False
    for _ in range(env.max_steps):
        a = agent.select_action(s, greedy=True)
        ns, r, term, trunc = env.step(a)
        greedy_steps += 1
        s = ns
        if term or trunc:
            greedy_reached = term and r > 0
            break

    return {
        'episodes': episodes,
        'last_50_success_rate': sum(recent_success) / max(1, len(recent_success)),
        'greedy_reached': greedy_reached,
        'greedy_steps': greedy_steps,
        'final_epsilon': agent.epsilon,
    }


def main() -> None:
    res = run_stage0_validation()
    print(
        f"[Stage 0 Grid Maze] episodes={res['episodes']} "
        f"last_50_success={res['last_50_success_rate']*100:.1f}% "
        f"greedy_reached={res['greedy_reached']} greedy_steps={res['greedy_steps']} "
        f"final_eps={res['final_epsilon']:.4f}"
    )


if __name__ == '__main__':
    main()

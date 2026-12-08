import argparse
import random
import time

from maze_bot_rl.action_executor import ActionExecutor
from maze_bot_rl.maze_environment import MazeEnvironment


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description='Run random-action episodes in MazeEnvironment.')
    parser.add_argument('--episodes', type=int, default=2, help='Number of episodes to run')
    parser.add_argument('--max-steps', type=int, default=15, help='Max steps per episode')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--config', type=str, default=None, help='Optional path to environment_config.yaml')
    parsed, _ = parser.parse_known_args(args)

    rng = random.Random(parsed.seed)
    env = MazeEnvironment(config_path=parsed.config)
    env._max_steps = min(env._max_steps, parsed.max_steps)

    print(
        f'MazeEnvironment initialized: num_states={env.num_states}, '
        f'num_actions={env.num_actions}, max_steps={env._max_steps}'
    )

    try:
        for ep in range(1, parsed.episodes + 1):
            state, info = env.reset()
            total_reward = 0.0
            print(
                f'[EP {ep}] RESET state={state} pose=({info["pose"][0]:.2f}, '
                f'{info["pose"][1]:.2f}, {info["pose"][2]:.2f}) goal_dist={info["goal_dist"]:.2f}m'
            )

            while True:
                action = rng.randrange(env.num_actions)
                next_state, reward, terminated, truncated, step_info = env.step(action)
                total_reward += reward
                act_name = ActionExecutor.ACTION_NAMES[action]
                print(
                    f'  step={step_info["step"]:2d} act={act_name:<12s} '
                    f'state={state:4d}->{next_state:4d} r={reward:+6.2f} '
                    f'goal_d={step_info["goal_dist"]:.2f}m min_lidar={step_info["min_lidar"]:.2f}m '
                    f'reason={step_info["reason"]}'
                )
                state = next_state
                if terminated or truncated:
                    print(
                        f'[EP {ep}] END reason={step_info["reason"]} '
                        f'terminated={terminated} truncated={truncated} '
                        f'total_reward={total_reward:.2f} revisits={step_info["revisits"]}'
                    )
                    break
                time.sleep(0.05)
    finally:
        env.close()


if __name__ == '__main__':
    main()

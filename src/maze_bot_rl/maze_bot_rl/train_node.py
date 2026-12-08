import argparse
from collections import Counter
import csv
import os
import random
import signal
import time
from typing import Dict, List, Optional

from ament_index_python.packages import get_package_share_directory
import numpy as np
import yaml

from maze_bot_rl.action_executor import ActionExecutor
from maze_bot_rl.maze_environment import MazeEnvironment, load_environment_config
from maze_bot_rl.q_learning_agent import QLearningAgent, QLearningConfig
from maze_bot_rl.state_encoder import StateEncoder, StateEncoderConfig
from maze_bot_rl.training_metrics import EpisodeMetric, TrainingMetricsRecorder


def load_training_config(config_path: Optional[str] = None) -> Dict:
    if config_path is None:
        pkg_share = get_package_share_directory('maze_bot_rl')
        config_path = os.path.join(pkg_share, 'config', 'training_config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def build_metadata(
    stage_name: str,
    env_cfg: Dict,
    train_cfg: Dict,
    agent: QLearningAgent,
    stages_trained: list,
) -> Dict:
    return {
        'state_encoder_version': '1.0',
        'state_mode': env_cfg['state_encoder']['state_mode'],
        'sensor_thresholds': {
            'lidar_near_threshold': env_cfg['state_encoder']['lidar_near_threshold'],
            'lidar_medium_threshold': env_cfg['state_encoder']['lidar_medium_threshold'],
            'goal_distance_bins': env_cfg['state_encoder']['goal_distance_bins'],
            'num_heading_bins': env_cfg['state_encoder']['num_heading_bins'],
            'regions': env_cfg['sensor']['regions'],
        },
        'action_mapping': ActionExecutor.ACTION_NAMES,
        'q_table_shape': [agent.num_states, agent.num_actions],
        'stage': stage_name,
        'gz_world_name': env_cfg['world']['gz_world_name'],
        'training_environments': stages_trained,
        'hyperparameters': train_cfg['hyperparameters'],
    }


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description='Train tabular Q-Learning in Gazebo.')
    parser.add_argument('--stage', type=str, default='stage1_basic', help='Curriculum stage key')
    parser.add_argument('--episodes', type=int, default=None, help='Override number of episodes')
    parser.add_argument('--max-steps', type=int, default=None, help='Override max steps/episode')
    parser.add_argument('--output-dir', type=str, default='artifacts/q_learning_run', help='Output directory')
    parser.add_argument('--resume', type=str, default=None, help='Checkpoint directory to resume from')
    parser.add_argument('--epsilon-override', type=float, default=None, help='Override epsilon after loading checkpoint')
    parser.add_argument('--epsilon-min', type=float, default=None, help='Override epsilon_min')
    parser.add_argument('--epsilon-decay', type=float, default=None, help='Override epsilon_decay')
    parser.add_argument('--eval-interval', type=int, default=0, help='Run read-only eval every N episodes')
    parser.add_argument('--eval-episodes', type=int, default=5, help='Episodes per periodic evaluation')
    parser.add_argument('--train-config', type=str, default=None, help='Path to training_config.yaml')
    parser.add_argument('--env-config', type=str, default=None, help='Path to environment_config.yaml')
    parsed, _ = parser.parse_known_args(args)

    train_cfg = load_training_config(parsed.train_config)
    env_cfg = load_environment_config(parsed.env_config)

    if parsed.stage not in train_cfg['stages']:
        raise ValueError(f"Unknown stage '{parsed.stage}'. Available: {list(train_cfg['stages'].keys())}")
    stage_cfg = train_cfg['stages'][parsed.stage]

    # Apply stage overrides to environment config
    env_cfg['world']['gz_world_name'] = stage_cfg['gz_world_name']
    env_cfg['world']['goal_x'] = float(stage_cfg['goal_xy'][0])
    env_cfg['world']['goal_y'] = float(stage_cfg['goal_xy'][1])
    env_cfg['state_encoder']['state_mode'] = stage_cfg['state_mode']

    hp = dict(train_cfg['hyperparameters'])
    if parsed.episodes is not None:
        hp['episodes'] = int(parsed.episodes)
    if parsed.max_steps is not None:
        hp['max_steps'] = int(parsed.max_steps)
    if parsed.epsilon_min is not None:
        hp['epsilon_min'] = float(parsed.epsilon_min)
    if parsed.epsilon_decay is not None:
        hp['epsilon_decay'] = float(parsed.epsilon_decay)
    env_cfg['episode']['max_steps'] = int(hp['max_steps'])
    train_cfg['hyperparameters'] = hp

    os.makedirs(parsed.output_dir, exist_ok=True)
    merged_env_path = os.path.join(parsed.output_dir, 'resolved_env_config.yaml')
    with open(merged_env_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(env_cfg, f, sort_keys=False)
    with open(os.path.join(parsed.output_dir, 'training_config.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(train_cfg, f, sort_keys=False)

    env = MazeEnvironment(config_path=merged_env_path, node_name='q_learning_trainer')
    agent = QLearningAgent(env.num_states, env.num_actions, QLearningConfig.from_dict(hp))

    start_ep = 1
    if parsed.resume:
        last_ep = agent.load_checkpoint(
            parsed.resume, expected_state_mode=env_cfg['state_encoder']['state_mode']
        )
        start_ep = last_ep + 1
        if parsed.epsilon_override is not None:
            agent.epsilon = float(parsed.epsilon_override)
        print(
            f'Resumed from {parsed.resume} (last_ep={last_ep}, epsilon={agent.epsilon:.4f})',
            flush=True,
        )

    recorder = TrainingMetricsRecorder(parsed.output_dir)
    spawn_poses = stage_cfg['spawn_poses']
    goal_poses = stage_cfg.get('goal_poses', [stage_cfg['goal_xy']])
    spawn_rng = random.Random(int(hp.get('seed', 42)))
    ckpt_interval = int(hp.get('checkpoint_interval', 50))
    total_episodes = int(hp['episodes'])
    metadata = build_metadata(parsed.stage, env_cfg, train_cfg, agent, [parsed.stage])
    periodic_eval_rows: List[Dict] = []

    def _run_periodic_eval(at_ep: int) -> None:
        saved_eps = agent.epsilon
        saved_gx, saved_gy = env._goal_x, env._goal_y
        eval_gx, eval_gy = float(stage_cfg['goal_xy'][0]), float(stage_cfg['goal_xy'][1])
        env._goal_x, env._goal_y = eval_gx, eval_gy
        env.encoder = StateEncoder(
            StateEncoderConfig.from_dict(env_cfg['state_encoder']),
            goal_xy=(eval_gx, eval_gy),
        )
        agent.epsilon = 0.0
        eval_poses = spawn_poses[: parsed.eval_episodes]
        goals, cols, truncs, steps_list, dists = 0, 0, 0, [], []
        for idx in range(parsed.eval_episodes):
            ex, ey, eyaw = eval_poses[idx % len(eval_poses)]
            est, _ = env.reset(options={'spawn_x': ex, 'spawn_y': ey, 'spawn_yaw': eyaw})
            while not stop_requested:
                act = agent.select_action(est, greedy=True)
                enst, _, eterm, etrunc, einfo = env.step(act)
                est = enst
                if eterm or etrunc:
                    r_str = einfo['reason']
                    if r_str == 'goal_reached':
                        goals += 1
                    elif r_str == 'collision':
                        cols += 1
                    else:
                        truncs += 1
                    steps_list.append(einfo['step'])
                    dists.append(einfo['goal_dist'])
                    break
        n_ev = max(1, len(steps_list))
        row = {
            'episode': at_ep,
            'eval_episodes': len(steps_list),
            'success_rate_pct': round(100.0 * goals / n_ev, 2),
            'collision_rate_pct': round(100.0 * cols / n_ev, 2),
            'truncation_rate_pct': round(100.0 * truncs / n_ev, 2),
            'mean_steps': round(float(np.mean(steps_list)) if steps_list else 0.0, 2),
            'mean_final_dist': round(float(np.mean(dists)) if dists else 0.0, 3),
        }
        periodic_eval_rows.append(row)
        ev_csv = os.path.join(parsed.output_dir, 'periodic_eval.csv')
        with open(ev_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(periodic_eval_rows)
        print(
            f'[PERIODIC EVAL @ EP {at_ep}] success={goals}/{n_ev} ({row["success_rate_pct"]:.1f}%) '
            f'col={cols}/{n_ev} mean_steps={row["mean_steps"]:.1f} mean_dist={row["mean_final_dist"]:.2f}m',
            flush=True,
        )
        env._goal_x, env._goal_y = saved_gx, saved_gy
        env.encoder = StateEncoder(
            StateEncoderConfig.from_dict(env_cfg['state_encoder']),
            goal_xy=(saved_gx, saved_gy),
        )
        agent.epsilon = saved_eps

    stop_requested = False
    action_totals = [0] * env.num_actions

    def _handle_signal(signum, frame):
        nonlocal stop_requested
        _ = (signum, frame)
        stop_requested = True
        print('\nShutdown signal received; finishing step and saving checkpoint...')

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        for ep in range(start_ep, total_episodes + 1):
            if stop_requested:
                break

            sx, sy, syaw = spawn_rng.choice(spawn_poses)
            gx, gy = spawn_rng.choice(goal_poses)
            env._goal_x, env._goal_y = float(gx), float(gy)
            env.encoder = StateEncoder(
                StateEncoderConfig.from_dict(env_cfg['state_encoder']),
                goal_xy=(float(gx), float(gy)),
            )
            state, info = env.reset(
                options={'spawn_x': sx, 'spawn_y': sy, 'spawn_yaw': syaw}
            )
            ep_t0 = time.monotonic()
            total_reward = 0.0
            state_counts: Counter = Counter([state])
            steps = 0
            goal_reached = 0
            collision = 0
            truncated = 0
            final_goal_dist = float(info['goal_dist'])

            while not stop_requested:
                action = agent.select_action(state, greedy=False)
                action_totals[action] += 1
                next_state, reward, term, trunc, step_info = env.step(action)
                agent.update(state, action, reward, next_state, terminated=term)

                total_reward += reward
                steps = int(step_info['step'])
                final_goal_dist = float(step_info['goal_dist'])
                state_counts[next_state] += 1
                state = next_state

                if term or trunc:
                    reason = step_info['reason']
                    goal_reached = 1 if reason == 'goal_reached' else 0
                    collision = 1 if reason == 'collision' else 0
                    truncated = 1 if trunc else 0
                    break

            duration = time.monotonic() - ep_t0
            total_visits = sum(state_counts.values())
            unique_states = len(state_counts)
            repeated_freq = (
                (total_visits - unique_states) / float(total_visits)
                if total_visits > 0
                else 0.0
            )

            s_cov_pct = 100.0 * float(np.sum(np.any(agent.visit_counts > 0, axis=1))) / agent.num_states
            sa_cov_pct = 100.0 * float(np.sum(agent.visit_counts > 0)) / (agent.num_states * agent.num_actions)

            recorder.add(
                EpisodeMetric(
                    episode=ep,
                    total_reward=total_reward,
                    steps=steps,
                    goal_reached=goal_reached,
                    collision=collision,
                    truncated=truncated,
                    duration_sec=duration,
                    final_goal_dist=final_goal_dist,
                    epsilon=agent.epsilon,
                    unique_states=unique_states,
                    repeated_state_freq=repeated_freq,
                    state_coverage_pct=s_cov_pct,
                    sa_coverage_pct=sa_cov_pct,
                    action_counts=','.join(str(x) for x in action_totals),
                )
            )

            print(
                f'[EP {ep:4d}/{total_episodes}] steps={steps:3d} R={total_reward:+7.2f} '
                f'goal={goal_reached} col={collision} trunc={truncated} '
                f'dist={final_goal_dist:.2f}m eps={agent.epsilon:.4f} '
                f's_cov={s_cov_pct:.1f}% sa_cov={sa_cov_pct:.1f}%',
                flush=True,
            )

            agent.decay_epsilon()

            if ckpt_interval > 0 and (ep % ckpt_interval == 0):
                ckpt_dir = os.path.join(parsed.output_dir, 'checkpoints', f'ckpt_ep_{ep}')
                agent.save_checkpoint(ckpt_dir, ep, metadata=metadata)
                recorder.save_csv()
                recorder.save_plots(action_totals=action_totals)

            if parsed.eval_interval > 0 and (ep % parsed.eval_interval == 0) and not stop_requested:
                _run_periodic_eval(ep)
    finally:
        last_ep = recorder.records[-1].episode if recorder.records else (start_ep - 1)
        np.save(os.path.join(parsed.output_dir, 'q_table.npy'), agent.q_table)
        np.save(os.path.join(parsed.output_dir, 'visit_counts.npy'), agent.visit_counts)
        agent.save_checkpoint(
            os.path.join(parsed.output_dir, 'checkpoints', 'latest'), last_ep, metadata=metadata
        )
        recorder.save_csv()
        recorder.save_plots(action_totals=action_totals)
        recorder.save_summary(metadata)
        env.close()
        print(f'Saved training artifacts to {parsed.output_dir}', flush=True)


if __name__ == '__main__':
    main()

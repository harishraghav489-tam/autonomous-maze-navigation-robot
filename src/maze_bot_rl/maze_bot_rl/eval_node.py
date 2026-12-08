import argparse
import csv
import json
import math
import os
import random
import signal
import time
from typing import Dict, List, Optional

import numpy as np
import yaml

from maze_bot_rl.action_executor import ActionExecutor
from maze_bot_rl.maze_environment import MazeEnvironment, load_environment_config
from maze_bot_rl.q_learning_agent import QLearningAgent, QLearningConfig
from maze_bot_rl.train_node import load_training_config


def load_readonly_q_table(q_table_path: str, expected_shape: tuple) -> np.ndarray:
    """Load a trained Q-table in read-only mode and verify shape."""
    q_table = np.load(q_table_path, mmap_mode='r')
    if q_table.shape != expected_shape:
        raise ValueError(
            f'Incompatible Q-table shape {q_table.shape}; expected {expected_shape}.'
        )
    return q_table


def load_readonly_visit_counts(vc_path: str, expected_shape: tuple) -> Optional[np.ndarray]:
    """Load visit_counts.npy in read-only mode if available."""
    if not os.path.exists(vc_path):
        return None
    vc = np.load(vc_path, mmap_mode='r')
    if vc.shape != expected_shape:
        return None
    return vc


def main(args=None) -> None:
    parser = argparse.ArgumentParser(
        description='Autonomous greedy (epsilon=0) Q-Learning inference & evaluation.'
    )
    parser.add_argument('--model-dir', type=str, default='artifacts/simple_maze_v2')
    parser.add_argument('--q-table', type=str, default=None)
    parser.add_argument('--stage', type=str, default=None)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--max-steps', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--multi-start', action='store_true', help='Cycle through valid start poses')
    parser.add_argument('--report-dir', type=str, default=None, help='Optional dir to save eval CSV/JSON')
    parser.add_argument('--spawn-x', type=float, default=None)
    parser.add_argument('--spawn-y', type=float, default=None)
    parser.add_argument('--spawn-yaw', type=float, default=None)
    parser.add_argument('--goal-x', type=float, default=None)
    parser.add_argument('--goal-y', type=float, default=None)
    parsed, _ = parser.parse_known_args(args)

    q_path = parsed.q_table or os.path.join(parsed.model_dir, 'q_table.npy')
    vc_path = os.path.join(parsed.model_dir, 'visit_counts.npy')
    if not os.path.exists(vc_path):
        vc_path = os.path.join(parsed.model_dir, 'checkpoints', 'latest', 'visit_counts.npy')

    meta_path = os.path.join(parsed.model_dir, 'model_metadata.json')
    resolved_env_path = os.path.join(parsed.model_dir, 'resolved_env_config.yaml')

    env_cfg = (
        load_environment_config(resolved_env_path)
        if os.path.exists(resolved_env_path)
        else load_environment_config(None)
    )

    metadata: Dict = {}
    if os.path.exists(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

    if parsed.stage:
        train_cfg = load_training_config(None)
        if parsed.stage not in train_cfg['stages']:
            raise ValueError(f"Unknown stage '{parsed.stage}'")
        st = train_cfg['stages'][parsed.stage]
        env_cfg['world']['gz_world_name'] = st['gz_world_name']
        env_cfg['world']['goal_x'] = float(st['goal_xy'][0])
        env_cfg['world']['goal_y'] = float(st['goal_xy'][1])
        env_cfg['state_encoder']['state_mode'] = st['state_mode']
        sx, sy, syaw = st['spawn_poses'][0]
        env_cfg['world']['spawn_x'] = float(sx)
        env_cfg['world']['spawn_y'] = float(sy)
        env_cfg['world']['spawn_yaw'] = float(syaw)

    if parsed.spawn_x is not None:
        env_cfg['world']['spawn_x'] = parsed.spawn_x
    if parsed.spawn_y is not None:
        env_cfg['world']['spawn_y'] = parsed.spawn_y
    if parsed.spawn_yaw is not None:
        env_cfg['world']['spawn_yaw'] = parsed.spawn_yaw
    if parsed.goal_x is not None:
        env_cfg['world']['goal_x'] = parsed.goal_x
    if parsed.goal_y is not None:
        env_cfg['world']['goal_y'] = parsed.goal_y
    env_cfg['episode']['max_steps'] = int(parsed.max_steps)

    # Verify identical state encoding configuration
    expected_mode = metadata.get('state_mode')
    actual_mode = env_cfg['state_encoder']['state_mode']
    if expected_mode and expected_mode != actual_mode:
        raise ValueError(f'Model state_mode "{expected_mode}" != "{actual_mode}".')

    tmp_cfg_path = '/tmp/maze_bot_eval_env_config.yaml'
    with open(tmp_cfg_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(env_cfg, f, sort_keys=False)

    env = MazeEnvironment(config_path=tmp_cfg_path, node_name='q_learning_evaluator')
    agent = QLearningAgent(
        env.num_states,
        env.num_actions,
        QLearningConfig(epsilon_start=0.0, epsilon_min=0.0, epsilon_decay=1.0, seed=parsed.seed),
    )
    agent.q_table = load_readonly_q_table(q_path, (env.num_states, env.num_actions))
    visit_counts = load_readonly_visit_counts(vc_path, (env.num_states, env.num_actions))
    agent.epsilon = 0.0

    # Valid start poses for simple_maze multi-start evaluation
    default_pose = (
        float(env_cfg['world']['spawn_x']),
        float(env_cfg['world']['spawn_y']),
        float(env_cfg['world']['spawn_yaw']),
    )
    multi_poses = [
        default_pose,
        (-3.5, -3.5, 1.5708),
        (0.0, -3.5, 0.0),
        (3.5, -3.5, 1.5708),
    ]

    print(
        f'Loaded READ-ONLY Q-table: {q_path} shape={agent.q_table.shape} '
        f'epsilon={agent.epsilon:.1f} world={env_cfg["world"]["gz_world_name"]} '
        f'state_mode={actual_mode} seed={parsed.seed}',
        flush=True,
    )

    stop_requested = False

    def _handle_sig(signum, frame):
        nonlocal stop_requested
        _ = (signum, frame)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    results: List[Dict] = []
    step_logs: List[Dict] = []
    unvisited_states_seen = set()
    unvisited_sa_count = 0
    total_eval_steps = 0

    try:
        for ep in range(1, parsed.episodes + 1):
            if stop_requested:
                break
            sx, sy, syaw = multi_poses[(ep - 1) % len(multi_poses)] if parsed.multi_start else default_pose
            state, info = env.reset(options={'spawn_x': sx, 'spawn_y': sy, 'spawn_yaw': syaw})
            t0 = time.monotonic()
            total_reward = 0.0
            print(
                f'[EVAL EP {ep}/{parsed.episodes}] start=({sx:.2f},{sy:.2f},{syaw:.2f}) '
                f'goal_dist={info["goal_dist"]:.2f}m',
                flush=True,
            )

            while not stop_requested:
                obs_before = env.get_observation()
                q_vals = [float(x) for x in agent.q_table[state]]
                action = agent.select_action(state, greedy=True)

                if visit_counts is not None:
                    state_visited = bool(np.any(visit_counts[state] > 0))
                    sa_visited = bool(visit_counts[state, action] > 0)
                else:
                    state_visited = bool(np.any(agent.q_table[state] != 0.0))
                    sa_visited = bool(agent.q_table[state, action] != 0.0)

                total_eval_steps += 1
                if not state_visited:
                    unvisited_states_seen.add(state)
                if not sa_visited:
                    unvisited_sa_count += 1

                next_state, reward, term, trunc, sinfo = env.step(action)
                total_reward += reward
                obs_after = env.get_observation()
                goal_d, rel_h = env.encoder.compute_goal_polar(
                    obs_after.robot_x, obs_after.robot_y, obs_after.robot_yaw
                )
                act_name = ActionExecutor.ACTION_NAMES[action]

                step_rec = {
                    'episode': ep,
                    'step': sinfo['step'],
                    'state': state,
                    'q_values': ','.join(f'{v:.3f}' for v in q_vals),
                    'action': act_name,
                    'x': round(obs_after.robot_x, 3),
                    'y': round(obs_after.robot_y, 3),
                    'yaw_deg': round(math.degrees(obs_after.robot_yaw), 1),
                    'lidar_l': round(obs_after.left_dist, 2),
                    'lidar_f': round(obs_after.front_dist, 2),
                    'lidar_r': round(obs_after.right_dist, 2),
                    'lidar_b': round(obs_after.back_dist, 2),
                    'rel_heading_deg': round(math.degrees(rel_h), 1),
                    'goal_dist': round(goal_d, 3),
                    'state_visited': state_visited,
                    'sa_visited': sa_visited,
                    'reason': sinfo['reason'],
                }
                step_logs.append(step_rec)

                if sinfo['step'] <= 5 or not state_visited or term or trunc:
                    q_str = ','.join(f'{v:.2f}' for v in q_vals)
                    print(
                        f'  s={sinfo["step"]:3d} st={state:4d} Q=[{q_str}] act={act_name:<12s} '
                        f'pose=({obs_after.robot_x:.2f},{obs_after.robot_y:.2f},{math.degrees(obs_after.robot_yaw):.0f}d) '
                        f'L/F/R/B=({obs_after.left_dist:.2f}/{obs_after.front_dist:.2f}/'
                        f'{obs_after.right_dist:.2f}/{obs_after.back_dist:.2f}) '
                        f'hdg={math.degrees(rel_h):.0f}d gd={goal_d:.2f}m '
                        f'vis=({state_visited},{sa_visited}) {sinfo["reason"]}',
                        flush=True,
                    )

                state = next_state
                if term or trunc:
                    dur = time.monotonic() - t0
                    results.append({
                        'episode': ep,
                        'reason': sinfo['reason'],
                        'steps': sinfo['step'],
                        'reward': total_reward,
                        'goal_dist': goal_d,
                        'duration_sec': dur,
                    })
                    print(
                        f'[EVAL EP {ep}] END reason={sinfo["reason"]} '
                        f'steps={sinfo["step"]} R={total_reward:.2f} '
                        f'final_goal_dist={goal_d:.2f}m dur={dur:.1f}s',
                        flush=True,
                    )
                    break
    finally:
        env.close()

    if results:
        n = len(results)
        goals = sum(1 for r in results if r['reason'] == 'goal_reached')
        cols = sum(1 for r in results if r['reason'] == 'collision')
        truncs = sum(1 for r in results if r['reason'] not in ('goal_reached', 'collision'))
        mean_steps = sum(r['steps'] for r in results) / n
        mean_dist = sum(r['goal_dist'] for r in results) / n
        summary = {
            'episodes': n,
            'success_rate_pct': round(100.0 * goals / n, 2),
            'collision_rate_pct': round(100.0 * cols / n, 2),
            'truncation_rate_pct': round(100.0 * truncs / n, 2),
            'mean_steps': round(mean_steps, 2),
            'mean_final_goal_dist_m': round(mean_dist, 3),
            'unvisited_states_encountered': len(unvisited_states_seen),
            'unvisited_sa_steps': unvisited_sa_count,
            'total_eval_steps': total_eval_steps,
        }
        print(
            f'\n=== EVALUATION SUMMARY ({n} episodes, epsilon=0.0, read-only) ===\n'
            f'Success Rate:       {goals}/{n} ({summary["success_rate_pct"]:.1f}%)\n'
            f'Collision Rate:     {cols}/{n} ({summary["collision_rate_pct"]:.1f}%)\n'
            f'Truncation Rate:    {truncs}/{n} ({summary["truncation_rate_pct"]:.1f}%)\n'
            f'Mean Steps:         {mean_steps:.1f}\n'
            f'Mean Final Dist:    {mean_dist:.2f}m\n'
            f'Unvisited States:   {len(unvisited_states_seen)} unique ({unvisited_sa_count}/{total_eval_steps} steps unvisited SA)',
            flush=True,
        )

        if parsed.report_dir:
            os.makedirs(parsed.report_dir, exist_ok=True)
            with open(os.path.join(parsed.report_dir, 'eval_summary.json'), 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2)
            if step_logs:
                with open(os.path.join(parsed.report_dir, 'eval_steps.csv'), 'w', newline='', encoding='utf-8') as f:
                    w = csv.DictWriter(f, fieldnames=list(step_logs[0].keys()))
                    w.writeheader()
                    w.writerows(step_logs)


if __name__ == '__main__':
    main()

import csv
from dataclasses import asdict, dataclass
import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class EpisodeMetric:
    """Per-episode diagnostic and learning metrics."""

    episode: int
    total_reward: float
    steps: int
    goal_reached: int
    collision: int
    truncated: int
    duration_sec: float
    final_goal_dist: float
    epsilon: float
    unique_states: int
    repeated_state_freq: float
    state_coverage_pct: float = 0.0
    sa_coverage_pct: float = 0.0
    action_counts: str = ''


class TrainingMetricsRecorder:
    """Records episode metrics, writes CSV/JSON/Markdown summaries, and plots curves."""

    def __init__(self, output_dir: str) -> None:
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.records: List[EpisodeMetric] = []

    def add(self, metric: EpisodeMetric) -> None:
        self.records.append(metric)

    def save_csv(self) -> str:
        path = os.path.join(self.output_dir, 'training_metrics.csv')
        fieldnames = [
            'episode',
            'total_reward',
            'steps',
            'goal_reached',
            'collision',
            'truncated',
            'duration_sec',
            'final_goal_dist',
            'epsilon',
            'unique_states',
            'repeated_state_freq',
            'state_coverage_pct',
            'sa_coverage_pct',
            'action_counts',
        ]
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in self.records:
                writer.writerow(asdict(rec))
        return path

    @staticmethod
    def _rolling(values: np.ndarray, window: int) -> np.ndarray:
        w = max(1, min(window, len(values)))
        out = np.empty_like(values, dtype=np.float64)
        for i in range(len(values)):
            start = max(0, i - w + 1)
            out[i] = float(np.mean(values[start : i + 1]))
        return out

    def save_plots(self, window: int = 20, action_totals: List[int] = None) -> str:
        if not self.records:
            return ''
        plot_dir = os.path.join(self.output_dir, 'plots')
        os.makedirs(plot_dir, exist_ok=True)
        plot_path = os.path.join(plot_dir, 'training_curves.png')

        eps = np.array([r.episode for r in self.records])
        rewards = np.array([r.total_reward for r in self.records], dtype=np.float64)
        goals = np.array([r.goal_reached for r in self.records], dtype=np.float64)
        collisions = np.array([r.collision for r in self.records], dtype=np.float64)
        epsilons = np.array([r.epsilon for r in self.records], dtype=np.float64)
        s_cov = np.array([r.state_coverage_pct for r in self.records], dtype=np.float64)
        sa_cov = np.array([r.sa_coverage_pct for r in self.records], dtype=np.float64)

        roll_reward = self._rolling(rewards, window)
        roll_success = self._rolling(goals, window) * 100.0
        roll_collision = self._rolling(collisions, window) * 100.0

        goal_eps = [r.episode for r in self.records if r.goal_reached]
        goal_steps = [r.steps for r in self.records if r.goal_reached]

        fig, axes = plt.subplots(4, 2, figsize=(13, 13))
        fig.suptitle('Tabular Q-Learning Training Metrics & Coverage', fontsize=14)

        axes[0, 0].plot(eps, rewards, alpha=0.6)
        axes[0, 0].set_title('Episode Reward')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(eps, roll_reward, color='tab:orange')
        axes[0, 1].set_title(f'Rolling Average Reward (w={min(window, len(eps))})')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot(eps, roll_success, color='tab:green')
        axes[1, 0].set_title('Success Rate (%)')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylim(-5, 105)
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].plot(eps, roll_collision, color='tab:red')
        axes[1, 1].set_title('Collision Rate (%)')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylim(-5, 105)
        axes[1, 1].grid(True, alpha=0.3)

        if goal_eps:
            axes[2, 0].plot(goal_eps, goal_steps, 'o-', color='tab:purple', markersize=4)
        else:
            axes[2, 0].text(0.5, 0.5, 'No goals reached yet', ha='center', va='center')
        axes[2, 0].set_title('Steps to Reach Goal')
        axes[2, 0].set_xlabel('Episode')
        axes[2, 0].grid(True, alpha=0.3)

        axes[2, 1].plot(eps, epsilons, color='tab:cyan')
        axes[2, 1].set_title('Epsilon Decay')
        axes[2, 1].set_xlabel('Episode')
        axes[2, 1].grid(True, alpha=0.3)

        axes[3, 0].plot(eps, s_cov, label='State Coverage %')
        axes[3, 0].plot(eps, sa_cov, label='State-Action Coverage %')
        axes[3, 0].set_title('Q-Table Coverage (%)')
        axes[3, 0].set_xlabel('Episode')
        axes[3, 0].legend()
        axes[3, 0].grid(True, alpha=0.3)

        if action_totals:
            labels = ['FWD', 'SL45', 'SR45', '180'][: len(action_totals)]
            axes[3, 1].bar(labels, action_totals, color='tab:blue')
        axes[3, 1].set_title('Cumulative Action Distribution')
        axes[3, 1].grid(True, axis='y', alpha=0.3)

        plt.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        return plot_path

    def save_summary(self, metadata: Dict) -> str:
        meta_path = os.path.join(self.output_dir, 'model_metadata.json')
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)

        summary_path = os.path.join(self.output_dir, 'training_summary.md')
        n = len(self.records)
        goals = sum(r.goal_reached for r in self.records)
        cols = sum(r.collision for r in self.records)
        truncs = sum(r.truncated for r in self.records)
        avg_r = float(np.mean([r.total_reward for r in self.records])) if n else 0.0
        avg_steps = float(np.mean([r.steps for r in self.records])) if n else 0.0
        final_eps = self.records[-1].epsilon if n else 0.0
        final_s_cov = self.records[-1].state_coverage_pct if n else 0.0
        final_sa_cov = self.records[-1].sa_coverage_pct if n else 0.0

        lines = [
            '# Training Summary',
            '',
            f'- **Stage:** `{metadata.get("stage", "custom")}`',
            f'- **World:** `{metadata.get("gz_world_name", "unknown")}`',
            f'- **State Mode:** `{metadata.get("state_mode", "unknown")}`',
            f'- **Q-Table Shape:** `{metadata.get("q_table_shape")}`',
            f'- **Episodes Completed:** {n}',
            f'- **Goals Reached:** {goals} ({(100.0 * goals / n) if n else 0.0:.1f}%)',
            f'- **Collisions:** {cols} ({(100.0 * cols / n) if n else 0.0:.1f}%)',
            f'- **Truncations:** {truncs} ({(100.0 * truncs / n) if n else 0.0:.1f}%)',
            f'- **Mean Episode Reward:** {avg_r:.2f}',
            f'- **Mean Steps/Episode:** {avg_steps:.1f}',
            f'- **Final Epsilon:** {final_eps:.4f}',
            f'- **Final State Coverage:** {final_s_cov:.2f}%',
            f'- **Final State-Action Coverage:** {final_sa_cov:.2f}%',
        ]
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        return summary_path

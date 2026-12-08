"""
Headless Batch Training Script for Predictive Q-Learning Space Debris Evasion.

Runs 2,500 headless simulation episodes, logs per-episode rewards and outcomes
to `training_metrics.json`, prints progress every 250 episodes, and saves the
learned Q-table to `q_table.json`.
"""

from __future__ import annotations

import json
import os
from collections import deque
from typing import Dict, List, Optional

from agent import QLearningAgent
from env import OrbitalEnv


def train_agent(
    episodes: int = 2500,
    q_table_path: str = "q_table.json",
    metrics_path: str = "training_metrics.json",
    agent: Optional[QLearningAgent] = None,
    seed: Optional[int] = 42,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Train a QLearningAgent headlessly in OrbitalEnv and persist model & metrics.

    Returns:
        Summary dictionary containing final rolling win rate and metrics paths.
    """
    env = OrbitalEnv(headless=True, seed=seed)
    if agent is None:
        agent = QLearningAgent(
            num_actions=env.NUM_ACTIONS,
            alpha=0.25,
            gamma=0.92,
            epsilon=1.0,
            epsilon_min=0.01,
            epsilon_decay=0.998,
            seed=seed,
        )

    episode_nums: List[int] = []
    rewards_log: List[float] = []
    successes_log: List[int] = []
    outcomes_log: List[str] = []
    rolling_win_rates: List[float] = []

    recent_outcomes: deque[int] = deque(maxlen=100)

    for ep in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        done = False
        outcome = "timeout"

        while not done:
            action = agent.choose_action(state, greedy=False)
            next_state, reward, done, info = env.step(action)
            agent.learn(state, action, reward, next_state, done=done)
            state = next_state
            total_reward += reward
            if done:
                outcome = str(info.get("outcome", "timeout"))

        agent.decay_epsilon()

        is_success = 1 if outcome == "success" else 0
        recent_outcomes.append(is_success)
        win_rate = (sum(recent_outcomes) / len(recent_outcomes)) * 100.0

        episode_nums.append(ep)
        rewards_log.append(round(total_reward, 3))
        successes_log.append(is_success)
        outcomes_log.append(outcome)
        rolling_win_rates.append(round(win_rate, 2))

        if verbose and (ep % 250 == 0 or ep == episodes):
            print(
                f"Episode {ep:4d}/{episodes} | "
                f"States Learned: {len(agent.q_table):2d} | "
                f"Epsilon: {agent.epsilon:.4f} | "
                f"Rolling Win Rate (100 ep): {win_rate:6.2f}%"
            )

    agent.save_model(q_table_path)

    metrics = {
        "total_episodes": episodes,
        "states_learned": len(agent.q_table),
        "final_epsilon": round(agent.epsilon, 6),
        "final_rolling_win_rate": rolling_win_rates[-1] if rolling_win_rates else 0.0,
        "episodes": episode_nums,
        "rewards": rewards_log,
        "successes": successes_log,
        "outcomes": outcomes_log,
        "rolling_win_rate": rolling_win_rates,
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if verbose:
        print(f"\nTraining complete. Model saved to '{os.path.abspath(q_table_path)}'.")
        print(f"Metrics saved to '{os.path.abspath(metrics_path)}'.")
        print(f"Final Rolling Win Rate: {metrics['final_rolling_win_rate']:.2f}%")

    return metrics


if __name__ == "__main__":
    train_agent(episodes=2500)

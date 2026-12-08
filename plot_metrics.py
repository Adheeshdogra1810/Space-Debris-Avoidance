"""
Publication-Ready Training Metrics Plotter.

Reads `training_metrics.json` and generates high-resolution matplotlib figures:
1. `reward_curve.png` — Episode vs. Total Reward with 100-episode moving average.
2. `win_rate_curve.png` — Episode vs. Rolling Success Rate (%) with 95% target line.
"""

from __future__ import annotations

import json
import os
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def moving_average(values: List[float], window: int = 100) -> List[float]:
    """Compute a trailing moving average over `window` elements."""
    avg: List[float] = []
    running_sum = 0.0
    for idx, val in enumerate(values):
        running_sum += val
        if idx >= window:
            running_sum -= values[idx - window]
            avg.append(running_sum / window)
        else:
            avg.append(running_sum / (idx + 1))
    return avg


def generate_plots(
    metrics_path: str = "training_metrics.json",
    reward_out: str = "reward_curve.png",
    win_rate_out: str = "win_rate_curve.png",
) -> None:
    """Load training metrics and save high-resolution reward and win-rate charts."""
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(
            f"Metrics file '{metrics_path}' not found. Run `python train.py` first."
        )

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    episodes: List[int] = metrics["episodes"]
    rewards: List[float] = metrics["rewards"]
    rolling_win_rate: List[float] = metrics["rolling_win_rate"]
    reward_ma = moving_average(rewards, window=100)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
        }
    )

    # 1. Episode vs. Total Reward
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    ax.plot(
        episodes,
        rewards,
        color="#93c5fd",
        alpha=0.45,
        linewidth=0.8,
        label="Episode Total Reward",
    )
    ax.plot(
        episodes,
        reward_ma,
        color="#1d4ed8",
        linewidth=2.2,
        label="100-Episode Moving Average",
    )
    ax.axhline(0.0, color="#64748b", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_title(
        "Predictive Q-Learning Convergence: Episode vs. Total Reward",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Training Episode", fontsize=11)
    ax.set_ylabel("Total Episode Reward", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(reward_out, dpi=300)
    plt.close(fig)

    # 2. Episode vs. Rolling Success Rate (%)
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    ax.plot(
        episodes,
        rolling_win_rate,
        color="#059669",
        linewidth=2.2,
        label="100-Episode Rolling Win Rate (%)",
    )
    ax.axhline(
        95.0,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label="95% Convergence Target",
    )
    if rolling_win_rate:
        final_wr = rolling_win_rate[-1]
        ax.scatter([episodes[-1]], [final_wr], color="#047857", zorder=5, s=40)
        ax.annotate(
            f"Final: {final_wr:.1f}%",
            xy=(episodes[-1], final_wr),
            xytext=(episodes[-1] - int(len(episodes) * 0.18), max(10.0, final_wr - 12.0)),
            arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.1},
            fontsize=10,
            fontweight="bold",
            color="#065f46",
        )

    ax.set_title(
        "Orbital Debris Evasion Performance: Rolling Success Rate",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Training Episode", fontsize=11)
    ax.set_ylabel("Rolling Win Rate (%)", fontsize=11)
    ax.set_ylim(-2, 105)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(win_rate_out, dpi=300)
    plt.close(fig)

    print(f"Saved '{os.path.abspath(reward_out)}' and '{os.path.abspath(win_rate_out)}'.")


if __name__ == "__main__":
    generate_plots()

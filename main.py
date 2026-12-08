"""
Interactive Live Pygame Simulation for Autonomous Space Debris Evasion.

Loads the trained Q-table (`q_table.json`), or trains a fresh agent if missing,
and renders the 60 FPS orbital simulation with Top Telemetry Bar, Bottom Live
Q-Value Inspector Panel, and interactive keyboard controls (M, T, R).
"""

from __future__ import annotations

import argparse
import builtins
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import pygame

from agent import QLearningAgent
from env import OrbitalEnv
from train import train_agent


Q_TABLE_PATH = "q_table.json"
METRICS_PATH = "training_metrics.json"


def load_or_train_agent(q_table_path: str = Q_TABLE_PATH) -> QLearningAgent:
    """Load `q_table.json` if available, otherwise run initial 2,500-episode training."""
    agent = QLearningAgent()
    if agent.load_model(q_table_path):
        builtins.print(f"Loaded Q-table from '{q_table_path}' ({len(agent.q_table)} states).")
        return agent

    print(f"'{q_table_path}' not found. Running initial 2,500-episode training...")
    train_agent(episodes=2500, q_table_path=q_table_path, metrics_path=METRICS_PATH, agent=agent)
    return agent


def draw_top_telemetry(
    screen: pygame.Surface,
    font_bold: pygame.font.Font,
    font_reg: pygame.font.Font,
    auto_mode: bool,
    episode: int,
    successes: int,
    crashes: int,
    fuel: float,
    bg_status: Optional[str],
) -> None:
    """Render the Top Telemetry Bar with mode, episode stats, win rate, and fuel."""
    bar_rect = pygame.Rect(0, 0, OrbitalEnv.WIDTH, OrbitalEnv.CORRIDOR_TOP - 2)
    pygame.draw.rect(screen, (14, 21, 38), bar_rect)
    pygame.draw.line(
        screen,
        (52, 74, 110),
        (0, OrbitalEnv.CORRIDOR_TOP - 2),
        (OrbitalEnv.WIDTH, OrbitalEnv.CORRIDOR_TOP - 2),
        1,
    )

    total_finished = successes + crashes
    win_rate = (successes / total_finished * 100.0) if total_finished > 0 else 0.0

    mode_text = "MODE: AUTONOMOUS AI" if auto_mode else "MODE: MANUAL (ARROWS)"
    mode_color = (85, 235, 155) if auto_mode else (250, 200, 75)
    mode_surf = font_bold.render(mode_text, True, mode_color)
    screen.blit(mode_surf, (14, 8))

    stats_text = (
        f"EP: {episode}   |   "
        f"SUCCESS: {successes}   |   "
        f"CRASH: {crashes}   |   "
        f"WIN RATE: {win_rate:5.1f}%   |   "
        f"FUEL: {fuel:5.1f}%"
    )
    stats_surf = font_reg.render(stats_text, True, (220, 230, 245))
    screen.blit(stats_surf, (14, 29))

    if bg_status:
        status_surf = font_bold.render(bg_status, True, (110, 210, 255))
        screen.blit(status_surf, status_surf.get_rect(topright=(OrbitalEnv.WIDTH - 14, 8)))
    else:
        hint_surf = font_reg.render("[M] Mode  [T] +500 Train  [R] Reset", True, (140, 160, 190))
        screen.blit(hint_surf, hint_surf.get_rect(topright=(OrbitalEnv.WIDTH - 14, 8)))


def draw_q_inspector(
    screen: pygame.Surface,
    font_bold: pygame.font.Font,
    font_reg: pygame.font.Font,
    state: Tuple[int, int, int, int],
    chosen_action: int,
    q_values: List[float],
) -> None:
    """Render the Bottom Live Q-Value Inspector Panel."""
    panel_top = OrbitalEnv.CORRIDOR_BOTTOM + 2
    panel_h = OrbitalEnv.HEIGHT - panel_top
    panel_rect = pygame.Rect(0, panel_top, OrbitalEnv.WIDTH, panel_h)
    pygame.draw.rect(screen, (14, 21, 38), panel_rect)
    pygame.draw.line(screen, (52, 74, 110), (0, panel_top), (OrbitalEnv.WIDTH, panel_top), 1)

    action_name = OrbitalEnv.ACTION_NAMES[chosen_action]
    state_lbl = font_bold.render(
        f"STATE (dist, rel_y, closing, wall): {state}", True, (185, 210, 245)
    )
    act_lbl = font_bold.render(f"ACTION: {action_name}", True, (250, 215, 95))
    screen.blit(state_lbl, (14, panel_top + 7))
    screen.blit(act_lbl, (420, panel_top + 7))

    short_labels = ["UP", "DOWN", "FWD", "BRAKE"]
    x_cursor = 14
    y_q = panel_top + 31
    for idx, label in enumerate(short_labels):
        is_chosen = idx == chosen_action
        box_w = 195
        box_rect = pygame.Rect(x_cursor, y_q - 3, box_w, 22)
        bg_col = (28, 62, 52) if is_chosen else (22, 32, 54)
        border_col = (75, 225, 145) if is_chosen else (55, 72, 105)
        text_col = (130, 255, 185) if is_chosen else (200, 212, 232)

        pygame.draw.rect(screen, bg_col, box_rect, border_radius=4)
        pygame.draw.rect(screen, border_col, box_rect, 1, border_radius=4)
        q_text = font_reg.render(f"[{label}] Q={q_values[idx]:+7.2f}", True, text_col)
        screen.blit(q_text, (x_cursor + 10, y_q))
        x_cursor += box_w + 13


def run_simulation(max_frames: Optional[int] = None) -> None:
    """Launch the interactive 60 FPS Pygame simulation loop."""
    agent = load_or_train_agent(Q_TABLE_PATH)
    env = OrbitalEnv(headless=False)

    font_bold = pygame.font.SysFont("consolas", 14, bold=True)
    font_reg = pygame.font.SysFont("consolas", 13)

    auto_mode = True
    episode = 1
    successes = 0
    crashes = 0
    state = env.reset()

    q_lock = threading.Lock()
    training_active = False
    status_msg: Optional[str] = None
    status_expires_at = 0.0
    outcome_flash_text: Optional[str] = None
    outcome_flash_color = (85, 235, 155)
    outcome_flash_frames = 0

    def background_train() -> None:
        nonlocal training_active, status_msg, status_expires_at
        try:
            temp_agent = QLearningAgent(
                alpha=agent.alpha,
                gamma=agent.gamma,
                epsilon=0.15,
                epsilon_min=agent.epsilon_min,
                epsilon_decay=0.995,
            )
            with q_lock:
                temp_agent.q_table = {k: list(v) for k, v in agent.q_table.items()}

            metrics = train_agent(
                episodes=500,
                q_table_path=Q_TABLE_PATH,
                metrics_path=METRICS_PATH,
                agent=temp_agent,
                seed=None,
                verbose=False,
            )
            with q_lock:
                agent.q_table = {k: list(v) for k, v in temp_agent.q_table.items()}
                agent.epsilon = temp_agent.epsilon

            wr = metrics.get("final_rolling_win_rate", 0.0)
            status_msg = f"+500 TRAIN DONE (WR: {wr:.1f}%)"
            status_expires_at = time.time() + 4.0
        finally:
            training_active = False

    running = True
    frame_count = 0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_m:
                    auto_mode = not auto_mode
                elif event.key == pygame.K_r:
                    state = env.reset()
                    episode += 1
                    outcome_flash_frames = 0
                elif event.key == pygame.K_t and not training_active:
                    training_active = True
                    status_msg = "TRAINING +500 EPISODES..."
                    status_expires_at = time.time() + 60.0
                    threading.Thread(target=background_train, daemon=True).start()

        if not running:
            break

        # Choose action (Autonomous AI greedy policy vs. Manual Arrow Keys)
        with q_lock:
            q_vals = list(agent.get_q_values(state))
            if auto_mode:
                action = agent.choose_action(state, greedy=True)
            else:
                keys = pygame.key.get_pressed()
                if keys[pygame.K_UP]:
                    action = 0
                elif keys[pygame.K_DOWN]:
                    action = 1
                elif keys[pygame.K_LEFT]:
                    action = 3
                else:
                    action = 2

        next_state, _, done, info = env.step(action)

        # Draw orbital scene + HUD panels
        env.draw_scene(env.screen)

        if status_msg and not training_active and time.time() > status_expires_at:
            status_msg = None

        draw_top_telemetry(
            env.screen,
            font_bold,
            font_reg,
            auto_mode=auto_mode,
            episode=episode,
            successes=successes,
            crashes=crashes,
            fuel=env.fuel,
            bg_status=status_msg,
        )
        draw_q_inspector(
            env.screen,
            font_bold,
            font_reg,
            state=state,
            chosen_action=action,
            q_values=q_vals,
        )

        if outcome_flash_frames > 0 and outcome_flash_text:
            banner = font_bold.render(outcome_flash_text, True, outcome_flash_color)
            env.screen.blit(banner, banner.get_rect(center=(OrbitalEnv.WIDTH // 2, 74)))
            outcome_flash_frames -= 1

        pygame.display.flip()
        env.clock.tick(OrbitalEnv.FPS)

        if done:
            outcome = info.get("outcome")
            if outcome == "success":
                successes += 1
                outcome_flash_text = "TARGET ORBIT REACHED (+120)"
                outcome_flash_color = (90, 245, 155)
            else:
                crashes += 1
                outcome_flash_text = "COLLISION DETECTED (-120)" if outcome == "crash" else "EPISODE TIMEOUT"
                outcome_flash_color = (255, 100, 100)
            outcome_flash_frames = 45
            episode += 1
            state = env.reset()
        else:
            state = next_state

        frame_count += 1
        if max_frames is not None and frame_count >= max_frames:
            running = False

    env.close()


def main() -> None:
    """CLI entry point for the interactive simulation."""
    parser = argparse.ArgumentParser(description="Autonomous Space Debris Evasion Demo")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame limit for automated verification.",
    )
    args = parser.parse_args()
    run_simulation(max_frames=args.max_frames)


if __name__ == "__main__":
    main()

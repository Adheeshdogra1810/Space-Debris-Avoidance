# Autonomous Space Debris Evasion System (Predictive Q-Learning)

A modular Python prototype using **Pygame** and **Tabular Q-Learning** for autonomous satellite navigation and predictive orbital debris evasion.

## Project Structure

- `requirements.txt` — Python dependencies (`pygame`, `matplotlib`)
- `env.py` — `OrbitalEnv`: 2D orbital corridor simulation (`850x520`, 60 FPS) with predictive 8-frame radar state discretization and shaped rewards
- `agent.py` — `QLearningAgent`: Tabular Q-Learning agent (`alpha=0.25`, `gamma=0.92`, `epsilon=1.0 -> 0.01`, `epsilon_decay=0.998`) with JSON save/load support
- `train.py` — Headless batch training script running 2,500 episodes and exporting `q_table.json` and `training_metrics.json`
- `plot_metrics.py` — Generates high-resolution `reward_curve.png` and `win_rate_curve.png` figures from `training_metrics.json`
- `main.py` — Interactive 60 FPS Pygame simulation with Top Telemetry Bar and Bottom Live Q-Value Inspector Panel

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the Agent (Headless)
```bash
python train.py
```
Runs 2,500 headless episodes, prints progress every 250 episodes, logs metrics to `training_metrics.json`, and saves the learned policy to `q_table.json`.

### 2. Generate Report Plots
```bash
python plot_metrics.py
```
Produces:
- `reward_curve.png` — Episode vs. Total Reward with a 100-episode moving average
- `win_rate_curve.png` — Episode vs. Rolling Success Rate (%) with the 95% convergence threshold

### 3. Run the Interactive Simulation
```bash
python main.py
```
Automatically loads `q_table.json` (or runs initial training if missing) and opens the live 60 FPS simulation.

## Interactive Controls

| Key | Action |
| --- | --- |
| `M` | Toggle between **Autonomous AI** and **Manual Arrow-Key** control |
| `T` | Run **+500** additional background training episodes on the fly |
| `R` | Reset the current episode with a fresh debris layout |
| `↑` / `↓` / `←` / `→` | Manual thrusters when in Manual Mode (`UP`, `DOWN`, `RETRO-BRAKE`, `CRUISE FWD`) |

## Architecture Overview

### Predictive State Space (`(dist_zone, rel_y, closing_in, wall_zone)`)
- **Radar Radius:** `140` px ahead (`-15 < dx < 140`)
- **8-Frame Look-Ahead:** `future_y = d_y + v_y * 8`, `pred_dy = future_y - sat_y`
- `dist_zone`: `0` (clear), `1` (critical `< 65` px), `2` (warning `65–140` px)
- `rel_y`: `0` (clear), `-1 / +1` (dead ahead within `28` px), `-2` (above), `2` (below)
- `closing_in`: `1` if debris vertical velocity moves toward the satellite's Y-level, else `0`
- `wall_zone`: `-1` (near top `< 85` px), `1` (near bottom `> HEIGHT - 85`), `0` (safe center)

### Action Space
- `0`: `THRUST UP` (`sat_y -= 4.5, sat_x += 1.8`)
- `1`: `THRUST DOWN` (`sat_y += 4.5, sat_x += 1.8`)
- `2`: `CRUISE FWD` (`sat_x += 3.2`)
- `3`: `RETRO-BRAKE` (`sat_x += 0.4`)

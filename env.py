"""
2D Orbital Simulation Environment for Autonomous Space Debris Evasion.

Provides the OrbitalEnv class supporting both fast headless training and
60 FPS Pygame visual rendering with predictive radar state discretization.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

State = Tuple[int, int, int, int]


class OrbitalEnv:
    """2D orbital corridor environment with dynamic debris and predictive radar."""

    WIDTH = 850
    HEIGHT = 520
    FPS = 60

    # Playable vertical corridor (leaves room for top telemetry & bottom Q-panel)
    CORRIDOR_TOP = 54
    CORRIDOR_BOTTOM = HEIGHT - 62

    TARGET_X = WIDTH - 75
    RADAR_RADIUS = 140
    CRITICAL_DIST = 65
    DEAD_AHEAD_BAND = 28
    WALL_MARGIN = 85
    LOOKAHEAD_FRAMES = 8

    SAT_START_X = 50.0
    SAT_START_Y = float(HEIGHT // 2)
    SAT_RADIUS = 9

    DEBRIS_LANES_X = (200, 300, 400, 500, 600, 680)
    DEBRIS_RADIUS = 11
    MAX_STEPS = 1200

    ACTION_NAMES: Dict[int, str] = {
        0: "THRUST UP",
        1: "THRUST DOWN",
        2: "CRUISE FWD",
        3: "RETRO-BRAKE",
    }
    NUM_ACTIONS = 4

    def __init__(self, headless: bool = True, seed: Optional[int] = None) -> None:
        """
        Initialize the orbital simulation environment.

        Args:
            headless: If True, skip Pygame window and font initialization for fast training.
            seed: Optional RNG seed for reproducible episodes.
        """
        self.headless = headless
        self.rng = random.Random(seed)

        # Static starfield: 90 stars (x, y, radius, brightness)
        star_rng = random.Random(42)
        self.stars: List[Tuple[int, int, int, int]] = [
            (
                star_rng.randint(0, self.WIDTH - 1),
                star_rng.randint(self.CORRIDOR_TOP, self.CORRIDOR_BOTTOM),
                star_rng.choice((1, 1, 1, 2)),
                star_rng.randint(110, 245),
            )
            for _ in range(90)
        ]

        self.sat_x: float = self.SAT_START_X
        self.sat_y: float = self.SAT_START_Y
        self.last_action: int = 2
        self.fuel: float = 100.0
        self.steps: int = 0
        self.done: bool = False
        self.outcome: Optional[str] = None
        self.debris: List[Dict[str, float]] = []

        # Pygame visual resources (lazy-initialized only in visual mode)
        self.pygame = None
        self.screen = None
        self.clock = None
        self.zone_font = None

        if not self.headless:
            self._init_pygame()

        self.reset()

    def _init_pygame(self) -> None:
        """Initialize Pygame display, clock, and environment fonts."""
        import pygame

        if not pygame.get_init():
            pygame.init()
        self.pygame = pygame
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        pygame.display.set_caption("Autonomous Space Debris Evasion — Predictive Q-Learning")
        self.clock = pygame.time.Clock()
        self.zone_font = pygame.font.SysFont("consolas", 13, bold=True)

    def reset(self) -> State:
        """Reset satellite position, fuel, and spawn 6 dynamic debris objects."""
        self.sat_x = self.SAT_START_X
        self.sat_y = self.SAT_START_Y
        self.last_action = 2
        self.fuel = 100.0
        self.steps = 0
        self.done = False
        self.outcome = None

        self.debris = []
        y_min = self.CORRIDOR_TOP + self.DEBRIS_RADIUS + 6
        y_max = self.CORRIDOR_BOTTOM - self.DEBRIS_RADIUS - 6

        for lane_x in self.DEBRIS_LANES_X:
            x_pos = float(lane_x + self.rng.randint(-8, 8))
            y_pos = self.rng.uniform(y_min, y_max)
            speed = self.rng.uniform(1.0, 2.2)
            vy = speed * self.rng.choice((-1.0, 1.0))
            self.debris.append(
                {
                    "x": x_pos,
                    "y": y_pos,
                    "vy": vy,
                    "r": float(self.DEBRIS_RADIUS),
                }
            )

        return self.get_state()

    def get_radar_contacts(self) -> List[Tuple[float, Dict[str, float]]]:
        """
        Return all debris objects inside the ahead radar arc (-15 < dx < radar_radius)
        and within the circular radar radius, sorted by Euclidean distance.
        """
        contacts: List[Tuple[float, Dict[str, float]]] = []
        for d in self.debris:
            dx = d["x"] - self.sat_x
            if -15.0 < dx < self.RADAR_RADIUS:
                dy = d["y"] - self.sat_y
                dist = math.hypot(dx, dy)
                if dist < self.RADAR_RADIUS:
                    contacts.append((dist, d))
        contacts.sort(key=lambda item: item[0])
        return contacts

    def get_state(self) -> State:
        """
        Compute the compact 4-tuple predictive state:
        (dist_zone, rel_y, closing_in, wall_zone)
        """
        if self.sat_y < self.WALL_MARGIN:
            wall_zone = -1
        elif self.sat_y > self.HEIGHT - self.WALL_MARGIN:
            wall_zone = 1
        else:
            wall_zone = 0

        contacts = self.get_radar_contacts()
        if not contacts:
            return (0, 0, 0, wall_zone)

        closest_dist, closest_debris = contacts[0]
        dist_zone = 1 if closest_dist < self.CRITICAL_DIST else 2

        # 8-frame linear trajectory look-ahead
        future_y = closest_debris["y"] + closest_debris["vy"] * self.LOOKAHEAD_FRAMES
        pred_dy = future_y - self.sat_y

        if pred_dy < -self.DEAD_AHEAD_BAND:
            rel_y = -2
        elif pred_dy < 0.0:
            rel_y = -1
        elif pred_dy <= self.DEAD_AHEAD_BAND:
            rel_y = 1
        else:
            rel_y = 2

        dy_now = closest_debris["y"] - self.sat_y
        closing_in = 1 if (dy_now * closest_debris["vy"]) < 0.0 else 0

        return (dist_zone, rel_y, closing_in, wall_zone)

    def _compute_step_reward(self, pre_state: State, action: int) -> float:
        """Compute shaped reward for taking `action` in `pre_state` before terminal checks."""
        dist_zone, rel_y, closing_in, wall_zone = pre_state
        reward = 0.0

        # Small forward progress reward; discourage unnecessary thrusting in clear space
        if action == 2:  # CRUISE FWD
            reward += 0.3
        elif action in (0, 1):  # THRUST UP / DOWN
            if dist_zone > 0:
                reward += 0.1
            elif (wall_zone == -1 and action == 1) or (wall_zone == 1 and action == 0):
                reward += 0.0  # Returning to safe center is neutral (no ping-pong loop)
            else:
                reward -= 0.5  # Unnecessary vertical thrust in clear space
        elif action == 3 and dist_zone == 0:  # RETRO-BRAKE in clear sky
            reward -= 0.6

        # Wall danger penalty for thrusting toward boundary; mild penalty for lingering in wall zone
        if (wall_zone == -1 and action == 0) or (wall_zone == 1 and action == 1):
            reward -= 6.0
        elif dist_zone == 0 and (
            (wall_zone == -1 and action != 1) or (wall_zone == 1 and action != 0)
        ):
            reward -= 0.8

        # Predictive evasion shaping when a threat is on radar
        if dist_zone > 0:
            threat_above = rel_y in (-1, -2)
            threat_below = rel_y in (1, 2)
            dead_ahead = rel_y in (-1, 1)

            # Penalty for steering into predicted threat path
            if (threat_above and action == 0) or (threat_below and action == 1):
                reward -= 5.0

            # Bonus for dodging away from predicted trajectory
            if dead_ahead:
                if (rel_y == -1 and action == 1) or (rel_y == 1 and action == 0):
                    reward += 3.8
                elif action == 3 and closing_in == 1 and (dist_zone == 2 or wall_zone != 0):
                    reward += 2.5
                elif action == 3 and dist_zone == 1 and wall_zone == 0:
                    reward -= 1.0
            elif dist_zone == 1 and closing_in == 1:
                if (rel_y == -2 and action == 1) or (rel_y == 2 and action == 0):
                    reward += 3.5

        return reward

    def step(self, action: int) -> Tuple[State, float, bool, Dict[str, object]]:
        """
        Advance the simulation by one frame using the given discrete thruster command.

        Returns:
            (next_state, reward, done, info)
        """
        if self.done:
            return self.get_state(), 0.0, True, {"outcome": self.outcome}

        pre_state = self.get_state()
        self.last_action = action
        self.steps += 1

        # Apply satellite kinematics
        if action == 0:  # THRUST UP
            self.sat_y -= 4.5
            self.sat_x += 1.8
            self.fuel = max(0.0, self.fuel - 0.25)
        elif action == 1:  # THRUST DOWN
            self.sat_y += 4.5
            self.sat_x += 1.8
            self.fuel = max(0.0, self.fuel - 0.25)
        elif action == 2:  # CRUISE FWD
            self.sat_x += 3.2
            self.fuel = max(0.0, self.fuel - 0.02)
        elif action == 3:  # RETRO-BRAKE
            self.sat_x += 0.4
            self.fuel = max(0.0, self.fuel - 0.15)
        else:
            raise ValueError(f"Invalid action {action}; expected 0..3.")

        # Clamp satellite within orbital corridor
        y_low = self.CORRIDOR_TOP + self.SAT_RADIUS + 2
        y_high = self.CORRIDOR_BOTTOM - self.SAT_RADIUS - 2
        self.sat_y = max(float(y_low), min(float(y_high), self.sat_y))

        # Advance debris and bounce within corridor bounds
        for d in self.debris:
            d["y"] += d["vy"]
            top_bound = self.CORRIDOR_TOP + d["r"]
            bot_bound = self.CORRIDOR_BOTTOM - d["r"]
            if d["y"] <= top_bound:
                d["y"] = top_bound
                d["vy"] = abs(d["vy"])
            elif d["y"] >= bot_bound:
                d["y"] = bot_bound
                d["vy"] = -abs(d["vy"])

        # Check collisions with debris
        for d in self.debris:
            if math.hypot(self.sat_x - d["x"], self.sat_y - d["y"]) < (self.SAT_RADIUS + d["r"]):
                self.done = True
                self.outcome = "crash"
                return self.get_state(), -120.0, True, {"outcome": "crash"}

        # Check Target Orbit arrival
        if self.sat_x >= self.TARGET_X:
            self.done = True
            self.outcome = "success"
            return self.get_state(), 120.0, True, {"outcome": "success"}

        # Safety timeout for stalled episodes
        if self.steps >= self.MAX_STEPS:
            self.done = True
            self.outcome = "timeout"
            return self.get_state(), -50.0, True, {"outcome": "timeout"}

        reward = self._compute_step_reward(pre_state, action)
        next_state = self.get_state()
        return next_state, reward, False, {"outcome": None}

    def draw_scene(self, surface=None) -> None:
        """Draw the space background, stars, target orbit, debris, radar, and satellite."""
        if self.headless or self.pygame is None:
            return
        pg = self.pygame
        target_surface = surface if surface is not None else self.screen
        if target_surface is None:
            return

        # 1. Dark space background & 90 static stars
        target_surface.fill((8, 12, 24))
        for sx, sy, sr, sb in self.stars:
            pg.draw.circle(target_surface, (sb, sb, min(255, sb + 15)), (sx, sy), sr)

        # Corridor boundary guide lines
        pg.draw.line(
            target_surface,
            (40, 56, 84),
            (0, self.CORRIDOR_TOP),
            (self.WIDTH, self.CORRIDOR_TOP),
            1,
        )
        pg.draw.line(
            target_surface,
            (40, 56, 84),
            (0, self.CORRIDOR_BOTTOM),
            (self.WIDTH, self.CORRIDOR_BOTTOM),
            1,
        )

        # 2. Green Target Orbit zone on the right (x >= WIDTH - 75)
        zone_w = self.WIDTH - self.TARGET_X
        zone_h = self.CORRIDOR_BOTTOM - self.CORRIDOR_TOP
        zone_surf = pg.Surface((zone_w, zone_h), pg.SRCALPHA)
        zone_surf.fill((22, 180, 95, 55))
        target_surface.blit(zone_surf, (self.TARGET_X, self.CORRIDOR_TOP))
        pg.draw.line(
            target_surface,
            (60, 235, 130),
            (self.TARGET_X, self.CORRIDOR_TOP),
            (self.TARGET_X, self.CORRIDOR_BOTTOM),
            2,
        )
        if self.zone_font is not None:
            lbl1 = self.zone_font.render("TARGET", True, (110, 250, 160))
            lbl2 = self.zone_font.render("ORBIT", True, (110, 250, 160))
            cx = self.TARGET_X + zone_w // 2
            cy = (self.CORRIDOR_TOP + self.CORRIDOR_BOTTOM) // 2
            target_surface.blit(lbl1, lbl1.get_rect(center=(cx, cy - 9)))
            target_surface.blit(lbl2, lbl2.get_rect(center=(cx, cy + 9)))

        # 3. Radar ring & red laser tracking lines
        contacts = self.get_radar_contacts()
        evading = len(contacts) > 0
        radar_color = (245, 210, 60) if evading else (55, 220, 120)

        sat_pos = (int(round(self.sat_x)), int(round(self.sat_y)))
        radar_surf = pg.Surface((self.RADAR_RADIUS * 2 + 4, self.RADAR_RADIUS * 2 + 4), pg.SRCALPHA)
        center_r = (self.RADAR_RADIUS + 2, self.RADAR_RADIUS + 2)
        pg.draw.circle(radar_surf, (*radar_color, 26), center_r, self.RADAR_RADIUS)
        pg.draw.circle(radar_surf, (*radar_color, 175), center_r, self.RADAR_RADIUS, 1)
        pg.draw.circle(radar_surf, (*radar_color, 95), center_r, self.CRITICAL_DIST, 1)
        target_surface.blit(
            radar_surf,
            (sat_pos[0] - self.RADAR_RADIUS - 2, sat_pos[1] - self.RADAR_RADIUS - 2),
        )

        # Red laser tracking lines & predicted 8-frame ghost marker
        for idx, (_, d) in enumerate(contacts):
            dx_pos = int(round(d["x"]))
            dy_pos = int(round(d["y"]))
            pg.draw.line(target_surface, (255, 65, 75), sat_pos, (dx_pos, dy_pos), 2 if idx == 0 else 1)
            if idx == 0:
                pred_y = int(round(d["y"] + d["vy"] * self.LOOKAHEAD_FRAMES))
                pred_y = max(self.CORRIDOR_TOP + 6, min(self.CORRIDOR_BOTTOM - 6, pred_y))
                pg.draw.circle(target_surface, (255, 165, 65), (dx_pos, pred_y), 5, 1)
                pg.draw.line(target_surface, (255, 140, 60), (dx_pos, dy_pos), (dx_pos, pred_y), 1)

        # 4. Dynamic circular red debris objects
        for d in self.debris:
            cx, cy = int(round(d["x"])), int(round(d["y"]))
            r = int(round(d["r"]))
            pg.draw.circle(target_surface, (140, 25, 35), (cx, cy), r + 3)
            pg.draw.circle(target_surface, (235, 55, 65), (cx, cy), r)
            pg.draw.circle(target_surface, (255, 130, 120), (cx - 4, cy - 4), max(3, r // 3))

        # 5. Satellite (main body, solar panels, thruster glow)
        self._draw_satellite(target_surface, sat_pos)

    def _draw_satellite(self, surface, sat_pos: Tuple[int, int]) -> None:
        """Render the satellite with metallic core, solar wings, and thruster plume."""
        pg = self.pygame
        sx, sy = sat_pos

        # Solar panels (top & bottom wings)
        panel_color = (45, 135, 225)
        panel_border = (140, 210, 255)
        top_panel = pg.Rect(sx - 6, sy - 18, 12, 10)
        bot_panel = pg.Rect(sx - 6, sy + 8, 12, 10)
        pg.draw.rect(surface, panel_color, top_panel, border_radius=2)
        pg.draw.rect(surface, panel_border, top_panel, 1, border_radius=2)
        pg.draw.rect(surface, panel_color, bot_panel, border_radius=2)
        pg.draw.rect(surface, panel_border, bot_panel, 1, border_radius=2)

        # Solar panel struts & grid lines
        pg.draw.line(surface, (180, 200, 220), (sx, sy - 8), (sx, sy + 8), 2)
        pg.draw.line(surface, (95, 175, 245), (sx - 6, sy - 13), (sx + 6, sy - 13), 1)
        pg.draw.line(surface, (95, 175, 245), (sx - 6, sy + 13), (sx + 6, sy + 13), 1)

        # Main spacecraft body + nose cone
        body_rect = pg.Rect(sx - 10, sy - 6, 18, 12)
        pg.draw.rect(surface, (215, 225, 238), body_rect, border_radius=3)
        pg.draw.rect(surface, (120, 140, 165), body_rect, 1, border_radius=3)
        nose_pts = [(sx + 8, sy - 5), (sx + 15, sy), (sx + 8, sy + 5)]
        pg.draw.polygon(surface, (250, 200, 75), nose_pts)

        # Thruster exhaust indicator based on last action
        if self.last_action == 2:  # CRUISE FWD
            pg.draw.polygon(surface, (90, 215, 255), [(sx - 10, sy - 3), (sx - 19, sy), (sx - 10, sy + 3)])
        elif self.last_action == 0:  # THRUST UP -> downward plume
            pg.draw.polygon(surface, (255, 180, 70), [(sx - 3, sy + 6), (sx, sy + 15), (sx + 3, sy + 6)])
        elif self.last_action == 1:  # THRUST DOWN -> upward plume
            pg.draw.polygon(surface, (255, 180, 70), [(sx - 3, sy - 6), (sx, sy - 15), (sx + 3, sy - 6)])
        elif self.last_action == 3:  # RETRO-BRAKE -> forward braking plume
            pg.draw.polygon(surface, (255, 110, 90), [(sx + 15, sy - 2), (sx + 22, sy), (sx + 15, sy + 2)])

    def render(self) -> None:
        """Render the environment scene and flip display (used when running standalone)."""
        if self.headless or self.pygame is None or self.screen is None:
            return
        self.draw_scene(self.screen)
        self.pygame.display.flip()
        if self.clock is not None:
            self.clock.tick(self.FPS)

    def close(self) -> None:
        """Cleanly shut down Pygame if it was initialized."""
        if not self.headless and self.pygame is not None:
            self.pygame.quit()
            self.screen = None
            self.clock = None

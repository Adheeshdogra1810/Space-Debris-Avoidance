"""
Tabular Q-Learning Agent for Autonomous Space Debris Evasion.

Implements epsilon-greedy exploration with random tie-breaking, Bellman
Q-value updates, epsilon decay, and clean JSON serialization of tuple states.
"""

from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional, Tuple

State = Tuple[int, int, int, int]


class QLearningAgent:
    """Tabular Q-Learning agent with 4 discrete thruster actions."""

    def __init__(
        self,
        num_actions: int = 4,
        alpha: float = 0.25,
        gamma: float = 0.92,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.998,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize Q-table and learning hyperparameters."""
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)
        self.q_table: Dict[State, List[float]] = {}

    def get_q_values(self, state: State) -> List[float]:
        """Return the 4 Q-values for `state`, initializing unseen states to zeros."""
        if state not in self.q_table:
            self.q_table[state] = [0.0] * self.num_actions
        return self.q_table[state]

    def choose_action(self, state: State, greedy: bool = False) -> int:
        """
        Select an action using epsilon-greedy policy with random tie-breaking.

        Args:
            state: Current 4-tuple state.
            greedy: If True, bypass exploration and pick the best known action.
        """
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.num_actions)

        q_vals = self.get_q_values(state)
        max_q = max(q_vals)
        best_actions = [idx for idx, val in enumerate(q_vals) if val == max_q]
        return self.rng.choice(best_actions)

    def learn(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        done: bool = False,
    ) -> None:
        """Update Q(state, action) using the standard Bellman optimality equation."""
        q_vals = self.get_q_values(state)
        current_q = q_vals[action]

        if done:
            target = reward
        else:
            next_max_q = max(self.get_q_values(next_state))
            target = reward + self.gamma * next_max_q

        q_vals[action] = current_q + self.alpha * (target - current_q)

    def decay_epsilon(self) -> None:
        """Apply exponential epsilon decay down to `epsilon_min`."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    @staticmethod
    def _state_to_str(state: State) -> str:
        """Serialize a state tuple into a JSON-safe string key."""
        return f"({state[0]}, {state[1]}, {state[2]}, {state[3]})"

    @staticmethod
    def _str_to_state(key: str) -> State:
        """Deserialize a JSON string key back into a 4-tuple of ints."""
        parts = [int(part.strip()) for part in key.strip("()[] ").split(",")]
        if len(parts) != 4:
            raise ValueError(f"Expected 4-element state key, got: {key!r}")
        return (parts[0], parts[1], parts[2], parts[3])

    def save_model(self, filepath: str = "q_table.json") -> None:
        """Save the Q-table to a JSON file, converting tuple keys to strings."""
        serializable = {
            self._state_to_str(state): [round(float(v), 6) for v in values]
            for state, values in sorted(self.q_table.items())
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)

    def load_model(self, filepath: str = "q_table.json") -> bool:
        """Load the Q-table from a JSON file, converting string keys back to tuples."""
        if not os.path.exists(filepath):
            return False
        with open(filepath, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.q_table = {
            self._str_to_state(k): [float(v) for v in vals]
            for k, vals in raw.items()
        }
        return True

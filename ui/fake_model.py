"""Fallback Self-Aware agent using heuristic rules and state-based confidence.

Matches the shared SelfAwareAgent contract:
  load(path=None)
  reset()
  act(state) -> int
  confidence(state, action) -> (mean, std)
  mode(state) -> "Normal" | "Cautious" | "Overloaded"
  explain(state) -> str
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from env.heuristic_agent import heuristic_action
from env.restaurant_env import (
    ACTION_CALL_HELPER,
    ACTION_CLEAN,
    ACTION_NAMES,
    ACTION_REST,
    ACTION_SERVE,
    ACTION_TAKE_ORDER,
)


class FakeSelfAwareAgent:
    """Drop-in fallback when ml.agent.SelfAwareAgent is not yet available."""

    def __init__(self) -> None:
        self._last_action: Optional[int] = None

    def load(self, path: Optional[str] = None) -> None:
        """No-op loader matching the SelfAwareAgent interface."""
        _ = path

    def reset(self) -> None:
        """Reset episode-local state."""
        self._last_action = None

    def act(self, state: np.ndarray) -> int:
        action = int(heuristic_action(state))
        self._last_action = action
        return action

    def confidence(self, state: np.ndarray, action: int) -> Tuple[float, float]:
        """Estimate (mean, std) probability of serving everyone in time."""
        stamina = float(state[0])
        cleanliness = float(state[1])
        stock = float(state[2])
        waiting_order = float(state[3])
        waiting_food = float(state[4])
        dirty = float(state[5])
        min_patience = float(state[6])
        queue_norm = float(state[7])

        workload = (
            0.45 * 0.5 * (waiting_order + waiting_food)
            + 0.35 * queue_norm
            + 0.20 * dirty
        )

        mean = (
            0.34 * stamina
            + 0.16 * cleanliness
            + 0.12 * stock
            + 0.36 * min_patience
            - 0.48 * workload
            + 0.16
        )

        # Extra fatigue penalty when stamina is very low under load
        if stamina < 0.25 and workload > 0.20:
            mean -= 0.16
        if min_patience < 0.35:
            mean -= 0.12

        # Slight adjustment if taking a helpful vs idle action
        if action == ACTION_REST and stamina < 0.30:
            mean += 0.03
        elif action == ACTION_SERVE and waiting_food > 0.0:
            mean += 0.02

        mean = float(np.clip(mean, 0.05, 0.98))
        std = float(np.clip(0.04 + 0.15 * (1.0 - mean) + 0.06 * workload, 0.03, 0.25))
        return mean, std

    def mode(self, state: np.ndarray) -> str:
        """Classify operating mode from confidence thresholds."""
        action = self.act(state)
        mean, _ = self.confidence(state, action)
        if mean >= 0.70:
            return "Normal"
        if mean >= 0.40:
            return "Cautious"
        return "Overloaded"

    def explain(self, state: np.ndarray) -> str:
        """Return a short human-readable explanation of the current decision."""
        action = self.act(state)
        mean, _ = self.confidence(state, action)
        mode_str = self.mode(state)

        stamina_pct = int(round(float(state[0]) * 100))
        clean_pct = int(round(float(state[1]) * 100))
        stock_pct = int(round(float(state[2]) * 100))
        n_order = int(round(float(state[3]) * 4))
        n_food = int(round(float(state[4]) * 4))
        n_dirty = int(round(float(state[5]) * 4))
        patience_pct = int(round(float(state[6]) * 100))

        if action == ACTION_REST:
            if stamina_pct < 30:
                return (
                    f"Action: Rest. Stamina is critical ({stamina_pct}%). "
                    f"Recovering now to avoid burnout."
                )
            return (
                f"Action: Rest. Dining room is calm; recharging stamina ({stamina_pct}%)."
            )

        if action == ACTION_CLEAN:
            return (
                f"Action: Clean. {n_dirty} dirty table(s) lowering hygiene "
                f"({clean_pct}%). Clearing for new guests."
            )

        if action == ACTION_SERVE:
            stock_note = " Low stock slowing kitchen!" if stock_pct < 25 else ""
            return (
                f"Action: Serve. {n_food} dish(es) waiting; lowest patience "
                f"{patience_pct}%.{stock_note}"
            )

        if action == ACTION_TAKE_ORDER:
            if n_order > 0:
                return (
                    f"Action: Take order. {n_order} table(s) ready to order "
                    f"(min patience {patience_pct}%)."
                )
            return (
                f"Action: {ACTION_NAMES[action]}. Status {mode_str} "
                f"({int(round(mean * 100))}% confidence)."
            )

        if action == ACTION_CALL_HELPER:
            return "Action: Call helper. Heavy workload detected; requesting backup."

        return f"Action: {ACTION_NAMES[action]} ({mode_str})."

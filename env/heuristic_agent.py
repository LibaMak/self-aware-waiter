"""Rule-based baseline macro-action agent for the physical RestaurantEnv."""

from __future__ import annotations

import numpy as np

from env.restaurant_env import (
    ACTION_CLEAN,
    ACTION_REST,
    ACTION_SERVE,
    ACTION_TAKE_ORDER,
)


def heuristic_action(state: np.ndarray) -> int:
    """Choose a physical macro-action using simple restaurant rules.

    State layout:
      0: stamina, 1: cleanliness, 2: stock,
      3: n_waiting_order/4, 4: n_waiting_food/4, 5: n_dirty/4,
      6: min_patience, 7: queue_len/6, 8: n_free/4
    """
    stamina = float(state[0])
    n_waiting_order = int(round(float(state[3]) * 4))
    n_waiting_food = int(round(float(state[4]) * 4))
    n_dirty = int(round(float(state[5]) * 4))
    min_patience = float(state[6])

    if stamina < 0.28:
        return ACTION_REST
    if n_waiting_food > 0:
        return ACTION_SERVE
    if n_waiting_order > 0:
        return ACTION_TAKE_ORDER
    if n_dirty >= 1:
        return ACTION_CLEAN
    if stamina < 0.65:
        return ACTION_REST
    return ACTION_TAKE_ORDER

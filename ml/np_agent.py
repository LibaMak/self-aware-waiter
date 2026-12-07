"""Pure NumPy inference agent (no PyTorch/matplotlib) for standalone distribution builds.

Implements the exact SelfAwareAgent API:
  load(path=None); reset(); act(state)->int;
  confidence(state, action)->(mean, std);
  mode(state)->"Normal"|"Cautious"|"Overloaded"; explain(state)->str
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from utils.paths import resource_path

N_ACTIONS = 5
ACTION_TAKE_ORDER = 0
ACTION_SERVE = 1
ACTION_CLEAN = 2
ACTION_REST = 3
ACTION_CALL_HELPER = 4

ACTION_NAMES = (
    "Take order",
    "Serve",
    "Clean",
    "Rest",
    "Call helper",
)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class SelfAwareAgent:
    """NumPy-only SelfAwareAgent loading weights from ml/checkpoints/weights.npz."""

    def __init__(self) -> None:
        self._dqn_weights: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        self._sm_weights: List[List[Tuple[np.ndarray, np.ndarray]]] = []
        self._conf_normal: float = 0.70
        self._conf_cautious: float = 0.40
        self._std_shift: float = 0.15
        self._loaded: bool = False
        self._helper_cd: int = 0
        self._last_mode: str = "Normal"
        self._last_action: int = ACTION_TAKE_ORDER

    def load(self, path: Optional[str] = None) -> None:
        """Load DQN and 3-MLP ensemble weights from weights.npz."""
        if path is None:
            npz_path = resource_path("ml/checkpoints/weights.npz")
        else:
            p = Path(path)
            npz_path = p if p.is_file() else (p / "weights.npz")

        data = np.load(npz_path, allow_pickle=False)
        self._dqn_weights = [
            (data[f"dqn_w{i}"].astype(np.float32), data[f"dqn_b{i}"].astype(np.float32))
            for i in range(3)
        ]

        n_ens = int(data["n_ensemble"])
        self._sm_weights = []
        for m_idx in range(n_ens):
            layers = [
                (data[f"sm{m_idx}_w{i}"].astype(np.float32), data[f"sm{m_idx}_b{i}"].astype(np.float32))
                for i in range(3)
            ]
            self._sm_weights.append(layers)

        self._conf_normal = float(data["conf_normal"])
        self._conf_cautious = float(data["conf_cautious"])
        self._std_shift = float(data["std_shift_threshold"])
        self._loaded = True

    def reset(self) -> None:
        """Reset per-episode internal tracking."""
        self._helper_cd = 0
        self._last_mode = "Normal"
        self._last_action = ACTION_TAKE_ORDER

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load(None)

    def _dqn_q_values(self, state: np.ndarray) -> np.ndarray:
        self._ensure_loaded()
        assert self._dqn_weights is not None
        x = np.asarray(state, dtype=np.float32)
        w0, b0 = self._dqn_weights[0]
        w1, b1 = self._dqn_weights[1]
        w2, b2 = self._dqn_weights[2]
        h = _relu(x @ w0.T + b0)
        h = _relu(h @ w1.T + b1)
        return h @ w2.T + b2

    def _dqn_action(self, state: np.ndarray) -> int:
        return int(np.argmax(self._dqn_q_values(state)))

    def confidence(self, state: np.ndarray, action: int) -> Tuple[float, float]:
        """Return (mean, std) predicted success probability across the 3-MLP ensemble."""
        self._ensure_loaded()
        s = np.asarray(state, dtype=np.float32).reshape(9)
        one_hot = np.zeros(N_ACTIONS, dtype=np.float32)
        act_clamped = int(np.clip(int(action), 0, N_ACTIONS - 1))
        one_hot[act_clamped] = 1.0
        x = np.concatenate([s, one_hot], axis=0)

        preds = []
        for layers in self._sm_weights:
            (w0, b0), (w1, b1), (w2, b2) = layers
            h = _relu(x @ w0.T + b0)
            h = _relu(h @ w1.T + b1)
            p = float(_sigmoid((h @ w2.T + b2)[0]))
            preds.append(p)

        mean = float(np.clip(np.mean(preds), 0.0, 1.0))
        std = float(np.clip(np.std(preds), 0.0, 1.0))
        return mean, std

    def mode(self, state: np.ndarray) -> str:
        """Return 'Normal', 'Cautious', or 'Overloaded' based on DQN action confidence."""
        dqn_act = self._dqn_action(state)
        mean, std = self.confidence(state, dqn_act)

        if mean >= self._conf_normal:
            level = 0
        elif mean >= self._conf_cautious:
            level = 1
        else:
            level = 2

        if std > self._std_shift:
            level = min(2, level + 1)

        return ("Normal", "Cautious", "Overloaded")[level]

    def _choose_action(self, state: np.ndarray, update_cooldown: bool) -> int:
        s = np.asarray(state, dtype=np.float32)
        stamina = float(s[0])
        cleanliness = float(s[1])
        n_waiting_order = int(round(float(s[3]) * 4))
        n_waiting_food = int(round(float(s[4]) * 4))
        n_dirty = int(round(float(s[5]) * 4))
        min_patience = float(s[6])
        queue_len = int(round(float(s[7]) * 6))

        dqn_act = self._dqn_action(s)
        op_mode = self.mode(s)
        chosen = dqn_act

        if op_mode == "Normal":
            if stamina <= 0.18 and dqn_act in (ACTION_TAKE_ORDER, ACTION_SERVE, ACTION_CLEAN):
                chosen = ACTION_REST
            else:
                chosen = dqn_act

        elif op_mode == "Cautious":
            busy_load = n_waiting_order + n_waiting_food + queue_len
            if stamina < 0.24:
                chosen = ACTION_REST
            elif self._helper_cd == 0 and busy_load >= 3:
                chosen = ACTION_CALL_HELPER
            elif n_waiting_food > 0 and min_patience < 0.55:
                chosen = ACTION_SERVE
            elif n_waiting_order > 0 and min_patience < 0.40:
                chosen = ACTION_TAKE_ORDER
            elif cleanliness < 0.22 and n_dirty > 0 and min_patience > 0.45:
                chosen = ACTION_CLEAN
            else:
                chosen = dqn_act

        else:  # Overloaded
            busy_load = n_waiting_order + n_waiting_food + queue_len
            if stamina < 0.24:
                chosen = ACTION_REST
            elif self._helper_cd == 0 and busy_load >= 2:
                chosen = ACTION_CALL_HELPER
            elif n_waiting_food > 0 and min_patience < 0.65:
                chosen = ACTION_SERVE
            elif n_waiting_order > 0 and min_patience < 0.45:
                chosen = ACTION_TAKE_ORDER
            elif cleanliness < 0.18 and n_dirty > 0 and min_patience > 0.35:
                chosen = ACTION_CLEAN
            elif dqn_act == ACTION_TAKE_ORDER and n_waiting_food > 0:
                chosen = ACTION_SERVE
            elif dqn_act == ACTION_TAKE_ORDER and stamina < 0.35:
                chosen = ACTION_REST
            else:
                chosen = dqn_act

        if update_cooldown:
            if self._helper_cd > 0:
                self._helper_cd -= 1
            if chosen == ACTION_CALL_HELPER:
                self._helper_cd = 5
            self._last_mode = op_mode
            self._last_action = chosen

        return int(chosen)

    def act(self, state: np.ndarray) -> int:
        """Select an action adapted to the agent's self-assessed confidence mode."""
        return self._choose_action(state, update_cooldown=True)

    def explain(self, state: np.ndarray) -> str:
        """Return a short human-readable explanation of the current decision."""
        s = np.asarray(state, dtype=np.float32)
        stamina_pct = int(round(float(s[0]) * 100))
        clean_pct = int(round(float(s[1]) * 100))
        stock_pct = int(round(float(s[2]) * 100))
        n_waiting = int(round(float(s[3]) * 4)) + int(round(float(s[4]) * 4))
        n_dirty = int(round(float(s[5]) * 4))
        queue_len = int(round(float(s[7]) * 6))

        op_mode = self.mode(s)
        chosen = self._choose_action(s, update_cooldown=False)
        mean, std = self.confidence(s, chosen)
        conf_pct = int(round(mean * 100))

        if op_mode == "Overloaded":
            if chosen == ACTION_CALL_HELPER:
                return (
                    f"Overloaded ({conf_pct}% conf) with {n_waiting + queue_len} guests waiting: "
                    f"calling helper for backup."
                )
            if chosen == ACTION_REST:
                return (
                    f"Stamina low ({stamina_pct}%) and {n_waiting} customers waiting: "
                    f"resting before taking new orders."
                )
            if chosen == ACTION_SERVE:
                return (
                    f"Overloaded ({conf_pct}% conf): prioritizing Serve to stop angry leaves "
                    f"and skipping new orders."
                )
            return (
                f"Overloaded ({conf_pct}% conf, std {std:.2f}): choosing {ACTION_NAMES[chosen]} "
                f"to stabilize floor."
            )

        if op_mode == "Cautious":
            if chosen == ACTION_REST:
                return (
                    f"Cautious ({conf_pct}% conf): stamina at {stamina_pct}%, resting early "
                    f"to avoid burnout."
                )
            if chosen == ACTION_CLEAN:
                return (
                    f"Cautious ({conf_pct}% conf): hygiene low ({clean_pct}%) with {n_dirty} "
                    f"dirty table(s), cleaning now."
                )
            if chosen == ACTION_CALL_HELPER:
                return (
                    f"Cautious ({conf_pct}% conf): heavy rush ({n_waiting + queue_len} waiting), "
                    f"calling helper."
                )
            stock_note = f" (stock {stock_pct}%)" if stock_pct < 30 else ""
            return (
                f"Cautious ({conf_pct}% conf): {ACTION_NAMES[chosen]} for {n_waiting} "
                f"waiting guest(s){stock_note}."
            )

        return (
            f"Normal ({conf_pct}% conf): following DQN -> {ACTION_NAMES[chosen]} "
            f"(stamina {stamina_pct}%, hygiene {clean_pct}%)."
        )

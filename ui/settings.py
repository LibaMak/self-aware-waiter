"""Speed control (0.25x..4x), fixed SIM_DT=0.05s accumulator, and settings persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from env.restaurant_env import SIM_DT
from utils.paths import user_data_dir

FPS: int = 30
TICK_SECONDS: float = SIM_DT           # 0.05s fixed simulation tick
MAX_TICKS_PER_FRAME: int = 40          # Drop leftover time silently if exceeded

ALL_SPEED_LEVELS: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
PLAY_SPEED_LEVELS: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
AGENT_SPEED_LEVELS: Tuple[float, ...] = ALL_SPEED_LEVELS

MAX_PLAY_SPEED: float = 2.0
MAX_AGENT_SPEED: float = 4.0
FAST_FORWARD_MULTIPLIER: float = 8.0   # Agent mode only (while F is held)

SETTINGS_JSON_PATH: Path = user_data_dir() / "settings.json"


def format_speed_label(speed: float) -> str:
    """Format speed cleanly (e.g. '1x', '0.5x', '0.25x', '1.5x', '4x')."""
    if abs(speed - round(speed)) < 1e-6:
        return f"{int(round(speed))}x"
    return f"{speed:g}x"


def _load_settings_dict() -> dict:
    try:
        if SETTINGS_JSON_PATH.exists():
            return dict(json.loads(SETTINGS_JSON_PATH.read_text(encoding="utf-8")))
    except Exception:
        pass
    return {}


def _save_settings_dict(data: dict) -> None:
    try:
        SETTINGS_JSON_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


def load_saved_agent_speed() -> float:
    """Load last chosen agent-mode speed from ui/settings.json (default 1.0x)."""
    data = _load_settings_dict()
    try:
        val = float(data.get("agent_speed", 1.0))
        if val in AGENT_SPEED_LEVELS:
            return val
    except Exception:
        pass
    return 1.0


def save_agent_speed(speed: float) -> None:
    """Persist chosen agent-mode speed to ui/settings.json."""
    data = _load_settings_dict()
    data["agent_speed"] = float(speed)
    _save_settings_dict(data)


def load_agent_clock_out() -> bool:
    """Return whether optional 'Agent may clock out' toggle is enabled (default False)."""
    data = _load_settings_dict()
    return bool(data.get("agent_clock_out", False))


def save_agent_clock_out(enabled: bool) -> None:
    """Persist 'Agent may clock out' toggle to ui/settings.json."""
    data = _load_settings_dict()
    data["agent_clock_out"] = bool(enabled)
    _save_settings_dict(data)


class SimulationPacer:
    """Time-accumulator pacer advancing fixed SIM_DT=0.05s ticks.

    - Default speed is always 1.0x (1 game second = 1 real second).
    - Play mode: allowed 0.25x..2.0x only; F fast-forward ignored.
    - Agent mode: allowed 0.25x..4.0x; held F gives 8.0x fast-forward.
    - Caps ticks per frame at MAX_TICKS_PER_FRAME (40), silently dropping excess time.
    """

    def __init__(
        self,
        mode: str = "agent",
        tick_seconds: float = TICK_SECONDS,
        max_ticks_per_frame: int = MAX_TICKS_PER_FRAME,
    ) -> None:
        self.tick_seconds: float = float(tick_seconds)
        self.max_ticks_per_frame: int = int(max_ticks_per_frame)
        self._mode: str = "play" if mode in ("play", "manual") else "agent"
        self._levels: Tuple[float, ...] = (
            PLAY_SPEED_LEVELS if self._mode == "play" else AGENT_SPEED_LEVELS
        )
        self._speed_idx: int = self._levels.index(1.0)
        self._accumulator: float = 0.0

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def speed_multiplier(self) -> float:
        return float(self._levels[self._speed_idx])

    @property
    def max_speed(self) -> float:
        return float(self._levels[-1])

    def set_mode(self, mode: str) -> None:
        """Switch between 'play' (max 2x) and 'agent' (max 4x), clamping current speed."""
        cur_speed = self.speed_multiplier
        self._mode = "play" if mode in ("play", "manual") else "agent"
        self._levels = PLAY_SPEED_LEVELS if self._mode == "play" else AGENT_SPEED_LEVELS
        self.set_speed_multiplier(cur_speed)

    def reset_accumulator(self) -> None:
        self._accumulator = 0.0

    def reset_speed(self) -> float:
        """Reset speed back to 1.0x (used on \\ key or new day in play mode)."""
        self._speed_idx = self._levels.index(1.0)
        return self.speed_multiplier

    def cycle_speed(self, delta: int) -> float:
        """Move one speed level down (-1) or up (+1) within allowed bounds."""
        new_idx = int(np.clip(self._speed_idx + delta, 0, len(self._levels) - 1))
        self._speed_idx = new_idx
        return self.speed_multiplier

    def set_speed_multiplier(self, multiplier: float) -> float:
        """Snap to closest allowed speed level for current mode (play <= 2x, agent <= 4x)."""
        clamped = float(np.clip(multiplier, self._levels[0], self._levels[-1]))
        best_idx = min(range(len(self._levels)), key=lambda i: abs(self._levels[i] - clamped))
        self._speed_idx = best_idx
        return self.speed_multiplier

    def effective_speed(self, fast_forward: bool = False) -> float:
        """Return effective multiplier (8x only when fast_forward held in agent mode)."""
        if fast_forward and self._mode != "play":
            return FAST_FORWARD_MULTIPLIER
        return self.speed_multiplier

    def advance(self, real_dt: float, fast_forward: bool = False) -> int:
        """Accumulate real_dt * effective_speed and return number of SIM_DT ticks to run."""
        dt = max(0.0, float(real_dt))
        mult = self.effective_speed(fast_forward=fast_forward)
        self._accumulator += dt * mult
        n_ticks = int(self._accumulator // self.tick_seconds)
        if n_ticks > self.max_ticks_per_frame:
            # Cap ticks per frame and silently drop leftover accumulator time
            self._accumulator = 0.0
            return self.max_ticks_per_frame
        if n_ticks > 0:
            self._accumulator -= n_ticks * self.tick_seconds
        return n_ticks

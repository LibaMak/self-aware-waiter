"""Shared constants, thresholds, ledger weights, difficulty ramp, and end messages."""

from __future__ import annotations

from typing import Dict, Tuple

# Day & warning thresholds
MAX_ANGRY_LEAVES: int = 5
DIRTY_SHUTDOWN_THRESHOLD: float = 0.10
DIRTY_SHUTDOWN_SECONDS: float = 20.0
DIRTY_FINE_THRESHOLD: float = 0.20
DIRTY_FINE_SECONDS: float = 20.0

WARN_STAMINA_THRESHOLD: float = 0.20
WARN_ANGRY_COUNT: int = 4
WARN_CLEANLINESS_THRESHOLD: float = 0.25

# Itemized coins ledger weights (proportional to RL reward)
COIN_SERVED: int = 10
COIN_TIP_MAX: int = 5
COIN_CLEAN_DUMP: int = 2
COIN_DAY_BONUS_BASE: int = 30
COIN_DAY_BONUS_PER_DAY: int = 5

COIN_ANGRY: int = 15
COIN_COLLAPSE: int = 20
COIN_HELPER: int = 3
COIN_TRASH_OVERFLOW: int = 5
COIN_DIRTY_FINE: int = 10

# Difficulty ramp (level = min(day - 1, MAX_DIFFICULTY_LEVEL))
MAX_DIFFICULTY_LEVEL: int = 12
DIFF_ARRIVAL_PER_LEVEL: float = 0.06       # +6% customer arrival rate per level
DIFF_PATIENCE_PER_LEVEL: float = 0.02      # -2% customer patience per level
DIFF_STAMINA_DRAIN_PER_LEVEL: float = 0.02 # +2% stamina drain per level
DIFF_GARBAGE_PER_LEVEL: float = 0.03       # +3% garbage generation per level
DIFF_RUSH_START_DAY: int = 3               # Spontaneous rush hours begin on Day 3
DIFF_RUSH_PROB_PER_SEC_PER_LEVEL: float = 0.0012
DIFF_RUSH_DURATION: float = 25.0

# Overnight reset constants
OVERNIGHT_MIN_STAMINA: float = 0.60
OVERNIGHT_CLEANLINESS: float = 0.70
OVERNIGHT_STOCK: float = 0.80
REST_DOOR_SPAWN: Tuple[float, float] = (18.5, 10.5)

# End reason codes & human-readable messages
END_REASON_TIME_UP = "TIME_UP"
END_REASON_STAMINA = "STAMINA_DEPLETED"
END_REASON_ANGRY = "TOO_MANY_ANGRY"
END_REASON_DIRTY = "DIRTY_SHUTDOWN"
END_REASON_QUIT_PLAYER = "QUIT_BY_PLAYER"
END_REASON_QUIT_AGENT = "QUIT_BY_PLAYER_DURING_AGENT"
END_REASON_AGENT_CLOCK_OUT = "AGENT_CLOCKED_OUT"

FAILURE_END_REASONS = frozenset(
    {
        END_REASON_STAMINA,
        END_REASON_ANGRY,
        END_REASON_DIRTY,
    }
)

END_MESSAGES: Dict[str, str] = {
    END_REASON_TIME_UP: "Day finished. Well done.",
    END_REASON_STAMINA: "You collapsed: stamina reached 0. Rest at the sofa before it gets low.",
    END_REASON_ANGRY: "Too many customers left angry (5 angry leaves).",
    END_REASON_DIRTY: "Health inspector closed the restaurant: too dirty.",
    END_REASON_QUIT_PLAYER: "You ended the run early.",
    END_REASON_QUIT_AGENT: "You stopped the agent's run.",
    END_REASON_AGENT_CLOCK_OUT: "Agent clocked out: low confidence and critical stamina for 30s.",
}

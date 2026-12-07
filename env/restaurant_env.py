"""Headless physical Self-Aware Waiter restaurant environment.

Strictly no pygame imports inside env/.
Preserves the exact 9-float state, 5 macro-actions, and shared RL contract,
while simulating continuous tile-grid walking, A* pathfinding, carrying state,
2-step cleaning (wipe -> dump at trash can), kitchen pickup, rest area, and service bell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np

from env.constants import (
    COIN_ANGRY,
    COIN_CLEAN_DUMP,
    COIN_COLLAPSE,
    COIN_DAY_BONUS_BASE,
    COIN_DAY_BONUS_PER_DAY,
    COIN_DIRTY_FINE,
    COIN_HELPER,
    COIN_SERVED,
    COIN_TIP_MAX,
    COIN_TRASH_OVERFLOW,
    DIFF_ARRIVAL_PER_LEVEL,
    DIFF_GARBAGE_PER_LEVEL,
    DIFF_PATIENCE_PER_LEVEL,
    DIFF_RUSH_DURATION,
    DIFF_RUSH_PROB_PER_SEC_PER_LEVEL,
    DIFF_RUSH_START_DAY,
    DIFF_STAMINA_DRAIN_PER_LEVEL,
    DIRTY_FINE_SECONDS,
    DIRTY_FINE_THRESHOLD,
    DIRTY_SHUTDOWN_SECONDS,
    DIRTY_SHUTDOWN_THRESHOLD,
    END_MESSAGES,
    END_REASON_ANGRY,
    END_REASON_DIRTY,
    END_REASON_STAMINA,
    END_REASON_TIME_UP,
    MAX_ANGRY_LEAVES,
    MAX_DIFFICULTY_LEVEL,
    OVERNIGHT_CLEANLINESS,
    OVERNIGHT_MIN_STAMINA,
    OVERNIGHT_STOCK,
    REST_DOOR_SPAWN,
)
from env.grid import (
    BELL_TILE,
    DOOR_ENTRY_TILE,
    GRID_H,
    GRID_W,
    HELPER_SPAWN,
    PICKUP_TILE,
    QUEUE_TILES,
    REST_SEAT_TILE,
    SHARED_GRID,
    TABLE_CENTERS,
    TABLE_SEAT_POS,
    TABLE_SERVICE_TILES,
    TRASH_TILE,
    WAITER_SPAWN,
    RestaurantGrid,
)

# Shared contract constants
N_STATE: int = 9
N_ACTIONS: int = 5
EPISODE_LEN: int = 300

# Physical simulation timing
SIM_DT: float = 0.05          # 20 physics ticks per game second
DAY_SECONDS: float = 180.0    # One day = 180 game seconds (or 300 macro-steps)
MAX_MACRO_SECONDS: float = 40.0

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


@dataclass
class Customer:
    """Represents a physical human customer in the restaurant."""

    customer_id: int
    patience: float
    max_patience: float
    color_idx: int = 0
    hair_idx: int = 0
    skin_idx: int = 0
    dish_type: int = 0
    pos: List[float] = field(default_factory=lambda: [1.5, 9.5])
    target_pos: List[float] = field(default_factory=lambda: [1.5, 9.5])
    facing: str = "right"
    walk_phase: float = 0.0
    visual_state: str = "queue"  # queue | walking_in | seated | leaving

    @property
    def normalized_patience(self) -> float:
        if self.max_patience <= 0.0:
            return 0.0
        return float(np.clip(self.patience / self.max_patience, 0.0, 1.0))


@dataclass
class Table:
    """Represents one of the 4 physical restaurant tables."""

    table_id: int
    state: str = "free"  # free | waiting_order | waiting_food | eating | dirty
    customer: Optional[Customer] = None
    cook_timer: float = 0.0   # game seconds remaining
    food_ready: bool = False
    eat_timer: float = 0.0    # game seconds remaining


class RestaurantEnv:
    """Headless top-down physical restaurant environment."""

    N_STATE: int = N_STATE
    N_ACTIONS: int = N_ACTIONS
    EPISODE_LEN: int = EPISODE_LEN
    SIM_DT: float = SIM_DT
    DAY_SECONDS: float = DAY_SECONDS

    NUM_TABLES: int = 4
    MAX_QUEUE: int = 6

    WAITER_BASE_SPEED: float = 4.6   # tiles / game second (brisk human walk)
    HELPER_SPEED: float = 5.4        # tiles / game second
    INTERACT_RADIUS: float = 1.65    # tiles

    HELPER_DURATION: float = 5.0     # game seconds
    HELPER_COOLDOWN: float = 20.0    # game seconds
    HELPER_COST: float = 3.0

    def __init__(self, seed: Optional[int] = None) -> None:
        self._initial_seed: Optional[int] = seed
        self._rng: np.random.Generator = np.random.default_rng(seed)
        self.grid: RestaurantGrid = SHARED_GRID
        self._difficulty: int = 0
        self._day: int = 1
        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Read-only properties for UI & tests
    # ------------------------------------------------------------------
    @property
    def t(self) -> int:
        return self._macro_t

    @property
    def game_time(self) -> float:
        return self._game_time

    @property
    def stamina(self) -> float:
        return self._stamina

    @property
    def cleanliness(self) -> float:
        return self._cleanliness

    @property
    def stock(self) -> float:
        return self._stock

    @property
    def tables(self) -> Tuple[Table, ...]:
        return tuple(self._tables)

    @property
    def queue(self) -> Tuple[Customer, ...]:
        return tuple(self._queue)

    @property
    def leaving_customers(self) -> Tuple[Customer, ...]:
        return tuple(self._leaving_customers)

    @property
    def customers(self) -> Tuple[Customer, ...]:
        seated = [tb.customer for tb in self._tables if tb.customer is not None]
        return tuple(seated + list(self._queue))

    @property
    def waiter_pos(self) -> Tuple[float, float]:
        return (self._waiter_pos[0], self._waiter_pos[1])

    @property
    def waiter_facing(self) -> str:
        return self._waiter_facing

    @property
    def waiter_carrying(self) -> str:
        return self._waiter_carrying  # "empty" | "tray" | "garbage"

    @property
    def carrying_table_id(self) -> Optional[int]:
        return self._carrying_table_id

    @property
    def waiter_anim(self) -> str:
        return self._waiter_anim  # idle | walk | wipe | rest | bell | dump | order

    @property
    def waiter_walk_phase(self) -> float:
        return self._waiter_walk_phase

    @property
    def waiter_path(self) -> Tuple[Tuple[int, int], ...]:
        return tuple(self._waiter_path)

    @property
    def current_task_text(self) -> str:
        return self._current_task_text

    @property
    def helper_active(self) -> bool:
        return self._helper_timer > 0.0

    @property
    def helper_timer(self) -> float:
        return self._helper_timer

    @property
    def helper_cooldown(self) -> float:
        return self._helper_cooldown

    @property
    def helper_pos(self) -> Tuple[float, float]:
        return (self._helper_pos[0], self._helper_pos[1])

    @property
    def helper_facing(self) -> str:
        return self._helper_facing

    @property
    def helper_walk_phase(self) -> float:
        return self._helper_walk_phase

    @property
    def rush_active(self) -> bool:
        return self._rush_timer > 0.0

    @property
    def rush_timer(self) -> float:
        return self._rush_timer

    @property
    def total_served(self) -> int:
        return self._total_served

    @property
    def total_angry(self) -> int:
        return self._total_angry

    @property
    def total_burnouts(self) -> int:
        return self._total_burnouts

    @property
    def episode_reward(self) -> float:
        return self._episode_reward

    @property
    def coins(self) -> int:
        return self.get_ledger()["net"]

    @property
    def day(self) -> int:
        return self._day

    @property
    def difficulty(self) -> int:
        return self._difficulty

    @property
    def end_reason(self) -> Optional[str]:
        return self._end_reason

    @property
    def end_message(self) -> str:
        if self._end_reason is None:
            return ""
        return END_MESSAGES.get(self._end_reason, "")

    @property
    def dirty_low_seconds(self) -> float:
        return self._dirty_low_seconds

    @property
    def trash_level(self) -> float:
        return self._trash_level

    @property
    def bin_full(self) -> bool:
        return self._trash_level >= 1.0

    @property
    def last_action(self) -> Optional[int]:
        return self._last_action

    @property
    def last_target_table(self) -> Optional[int]:
        return self._last_target_table

    @property
    def kitchen_ready_count(self) -> int:
        return sum(
            1
            for tb in self._tables
            if tb.state == "waiting_food"
            and tb.food_ready
            and not (self._waiter_carrying == "tray" and self._carrying_table_id == tb.table_id)
        )

    @property
    def star_rating(self) -> float:
        total = self._total_served + self._total_angry
        if total == 0:
            return 5.0
        ratio = self._total_served / total
        rating = 1.0 + 4.0 * ratio - 0.5 * (1.0 - self._cleanliness)
        return float(np.clip(rating, 1.0, 5.0))

    # ------------------------------------------------------------------
    # Shared contract methods
    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self._initial_seed = seed
            self._rng = np.random.default_rng(seed)
        elif self._initial_seed is not None:
            self._rng = np.random.default_rng(self._initial_seed)
        else:
            self._rng = np.random.default_rng()

        self._macro_t: int = 0
        self._game_time: float = 0.0
        self._stamina: float = 1.0
        self._cleanliness: float = 1.0
        self._stock: float = 1.0
        self._day: int = 1
        self._difficulty: int = 0

        self._tables: List[Table] = [Table(table_id=i) for i in range(self.NUM_TABLES)]
        self._queue: List[Customer] = []
        self._leaving_customers: List[Customer] = []
        self._next_customer_id: int = 1

        # Physical waiter state
        self._waiter_pos: List[float] = [WAITER_SPAWN[0], WAITER_SPAWN[1]]
        self._waiter_facing: str = "down"
        self._waiter_carrying: str = "empty"
        self._carrying_table_id: Optional[int] = None
        self._waiter_anim: str = "idle"
        self._waiter_walk_phase: float = 0.0
        self._waiter_path: List[Tuple[int, int]] = []
        self._current_task_text: str = "Idle"

        # Physical helper state
        self._helper_timer: float = 0.0
        self._helper_cooldown: float = 0.0
        self._helper_pos: List[float] = [HELPER_SPAWN[0], HELPER_SPAWN[1]]
        self._helper_facing: str = "down"
        self._helper_walk_phase: float = 0.0
        self._helper_action_cd: float = 0.0

        self._rush_timer: float = 0.0
        self._trash_level: float = 0.0
        self._dirty_low_seconds: float = 0.0
        self._dirty_fine_seconds: float = 0.0

        self._total_served: int = 0
        self._total_angry: int = 0
        self._total_burnouts: int = 0
        self._episode_reward: float = 0.0
        self._end_reason: Optional[str] = None
        self._day_bonus_awarded: bool = False
        self._init_ledger()

        self._last_action: Optional[int] = None
        self._last_target_table: Optional[int] = None

        # Human interactive task state (for --mode play)
        self._human_busy_kind: Optional[str] = None
        self._human_busy_timer: float = 0.0
        self._human_busy_table: Optional[int] = None
        self._human_resting: bool = False
        self._human_task_start_state: Optional[np.ndarray] = None
        self._human_task_reward_acc: float = 0.0
        self._human_task_macro: Optional[int] = None
        self._human_rest_elapsed: float = 0.0

        # Start with 2 initial seated customers
        for _ in range(2):
            self._spawn_customer(instant_seat=True)
        self._seat_from_queue(instant=True)

        return self._get_state()

    def set_difficulty(self, level: int) -> None:
        """Set difficulty ramp level in [0, MAX_DIFFICULTY_LEVEL]."""
        self._difficulty = int(np.clip(int(level), 0, MAX_DIFFICULTY_LEVEL))

    def start_next_day_state(self, day: int, carry_stamina: Optional[float] = None) -> np.ndarray:
        """Apply overnight reset for Day N+1 while carrying over stamina >= 0.6."""
        self._day = max(1, int(day))
        self.set_difficulty(self._day - 1)
        prev_stamina = self._stamina if carry_stamina is None else float(carry_stamina)

        self._macro_t = 0
        self._game_time = 0.0
        self._stamina = float(min(1.0, max(prev_stamina, OVERNIGHT_MIN_STAMINA)))
        self._cleanliness = OVERNIGHT_CLEANLINESS
        self._stock = OVERNIGHT_STOCK

        self._tables = [Table(table_id=i) for i in range(self.NUM_TABLES)]
        self._queue = []
        self._leaving_customers = []

        self._waiter_pos = [REST_DOOR_SPAWN[0], REST_DOOR_SPAWN[1]]
        self._waiter_facing = "left"
        self._waiter_carrying = "empty"
        self._carrying_table_id = None
        self._waiter_anim = "idle"
        self._waiter_walk_phase = 0.0
        self._waiter_path = []
        self._current_task_text = f"Day {self._day} ready"

        self._helper_timer = 0.0
        self._helper_cooldown = 0.0
        self._helper_pos = [HELPER_SPAWN[0], HELPER_SPAWN[1]]
        self._helper_action_cd = 0.0

        self._rush_timer = 0.0
        self._trash_level = 0.0
        self._dirty_low_seconds = 0.0
        self._dirty_fine_seconds = 0.0

        self._total_served = 0
        self._total_angry = 0
        self._total_burnouts = 0
        self._episode_reward = 0.0
        self._end_reason = None
        self._day_bonus_awarded = False
        self._init_ledger()

        self._last_action = None
        self._last_target_table = None

        self._human_busy_kind = None
        self._human_busy_timer = 0.0
        self._human_busy_table = None
        self._human_resting = False
        self._human_task_start_state = None
        self._human_task_reward_acc = 0.0
        self._human_task_macro = None
        self._human_rest_elapsed = 0.0

        for _ in range(2):
            self._spawn_customer(instant_seat=True)
        self._seat_from_queue(instant=True)
        return self._get_state()

    def _init_ledger(self) -> None:
        self._ledger_items: Dict[str, Tuple[int, int]] = {
            "Served customers": (0, 0),
            "Tips": (0, 0),
            "Tables cleaned": (0, 0),
            "Day-complete bonus": (0, 0),
            "Angry leaves": (0, 0),
            "Stamina collapse": (0, 0),
            "Helper called": (0, 0),
            "Trash overflow": (0, 0),
            "Dirty fine": (0, 0),
        }

    def _record_ledger(self, label: str, count_delta: int, coins_delta: int) -> None:
        prev_c, prev_val = self._ledger_items.get(label, (0, 0))
        self._ledger_items[label] = (prev_c + int(count_delta), prev_val + int(coins_delta))

    def get_ledger(self) -> Dict:
        """Return itemized coins ledger: {items, earned, lost, net}."""
        items = []
        earned = 0
        lost = 0
        for label, (count, coins) in self._ledger_items.items():
            if count == 0 and coins == 0:
                continue
            items.append({"label": label, "count": int(count), "coins": int(coins)})
            if coins >= 0:
                earned += int(coins)
            else:
                lost += int(-coins)
        return {
            "items": items,
            "earned": int(earned),
            "lost": int(lost),
            "net": int(earned - lost),
        }

    def trigger_rush(self, duration: int = 40) -> None:
        """Raise customer arrival rate for `duration` game seconds."""
        self._rush_timer = max(self._rush_timer, float(max(0, duration)))

    def set_stamina(self, v: float) -> None:
        """Set waiter stamina in [0, 1] for stress tests."""
        self._stamina = float(np.clip(v, 0.0, 1.0))

    def set_stock(self, v: float) -> None:
        """Set kitchen stock in [0, 1] for stress tests."""
        self._stock = float(np.clip(v, 0.0, 1.0))

    def _finalize_day_if_needed(self) -> None:
        if self._end_reason is None and (self._game_time >= self.DAY_SECONDS or self._macro_t >= self.EPISODE_LEN):
            self._end_reason = END_REASON_TIME_UP
        if self._end_reason == END_REASON_TIME_UP and not self._day_bonus_awarded:
            bonus = COIN_DAY_BONUS_BASE + COIN_DAY_BONUS_PER_DAY * max(0, self._day - 1)
            self._record_ledger("Day-complete bonus", 1, bonus)
            self._day_bonus_awarded = True

    def _is_done(self) -> bool:
        if self._end_reason is not None:
            return True
        if self._game_time >= self.DAY_SECONDS or self._macro_t >= self.EPISODE_LEN:
            self._finalize_day_if_needed()
            return True
        return False

    def _make_info(
        self,
        served: int,
        angry_left: int,
        burnout: bool,
    ) -> Dict:
        done_now = self._is_done()
        if done_now:
            self._finalize_day_if_needed()
        ledger = self.get_ledger()
        return {
            "served": int(served),
            "angry_left": int(angry_left),
            "burnout": bool(burnout),
            "t": int(self._macro_t),
            "game_time": float(self._game_time),
            "total_served": int(self._total_served),
            "total_angry": int(self._total_angry),
            "end_reason": self._end_reason if done_now else None,
            "end_message": self.end_message if done_now else "",
            "ledger": ledger,
        }

    # ------------------------------------------------------------------
    # Macro-action execution: step_iter (tick-by-tick) and step (full macro)
    # ------------------------------------------------------------------
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Run macro-action to completion internally and return standard RL tuple."""
        total_r = 0.0
        total_served = 0
        total_angry = 0
        any_burnout = False

        for r, sv, ang, bo in self._run_macro_ticks(action):
            total_r += r
            total_served += sv
            total_angry += ang
            if bo:
                any_burnout = True

        return (
            self._get_state(),
            float(total_r),
            bool(self._is_done()),
            self._make_info(total_served, total_angry, any_burnout),
        )

    def step_iter(
        self,
        action: int,
    ) -> Generator[Tuple[np.ndarray, float, bool, Dict], None, None]:
        """Yield (state, tick_reward, done, info) every SIM_DT=0.05s until macro-action finishes."""
        for r, sv, ang, bo in self._run_macro_ticks(action):
            yield self._get_state(), float(r), bool(self._is_done()), self._make_info(sv, ang, bo)

    def _run_macro_ticks(
        self,
        action: int,
    ) -> Generator[Tuple[float, int, int, bool], None, None]:
        """Core macro-action generator yielding lightweight (reward, served, angry, burnout) per tick."""
        if self._is_done():
            yield 0.0, 0, 0, False
            return

        act = int(action) if isinstance(action, (int, np.integer)) else -1
        self._last_action = act
        self._last_target_table = None
        self._macro_t += 1

        # Validate macro-action feasibility immediately
        if not self._is_macro_feasible(act):
            self._current_task_text = f"{ACTION_NAMES[act] if 0 <= act < 5 else 'Invalid'}: nothing to do"
            self._waiter_anim = "idle"
            self._waiter_path = []
            # Advance 0.8s of idle time plus small -0.5 penalty so agents can't end the day early by spamming invalid actions
            pen_applied = False
            for _ in range(16):
                if self._is_done():
                    break
                tick_r, sv, ang, bo = self._advance_world_tick(working=False, walking=False)
                if not pen_applied:
                    tick_r -= 0.5
                    self._episode_reward -= 0.5
                    pen_applied = True
                yield tick_r, sv, ang, bo
            if not pen_applied:
                self._episode_reward -= 0.5
                yield -0.5, 0, 0, False
            return

        elapsed = 0.0

        # Helper to run walking until reaching a target tile
        def walk_to_tile(goal_tile: Tuple[int, int], label: str):
            nonlocal elapsed
            self._current_task_text = label
            gx, gy = goal_tile[0] + 0.5, goal_tile[1] + 0.5
            start_t = (int(self._waiter_pos[0]), int(self._waiter_pos[1]))
            self._waiter_path = self.grid.find_path(start_t, goal_tile)
            while elapsed < MAX_MACRO_SECONDS and not self._is_done():
                arrived = self._move_waiter_along_path(gx, gy)
                tick_r, sv, ang, bo = self._advance_world_tick(working=False, walking=not arrived)
                elapsed += SIM_DT
                yield tick_r, sv, ang, bo
                if arrived:
                    break

        # Helper to perform a timed stationary work animation
        def do_work(duration: float, anim: str, label: str):
            nonlocal elapsed
            self._waiter_path = []
            self._waiter_anim = anim
            self._current_task_text = label
            rem = duration
            while rem > 0.0 and elapsed < MAX_MACRO_SECONDS and not self._is_done():
                rem -= SIM_DT
                tick_r, sv, ang, bo = self._advance_world_tick(working=True, walking=False)
                elapsed += SIM_DT
                yield tick_r, sv, ang, bo

        # ---- 0: TAKE ORDER ----
        if act == ACTION_TAKE_ORDER:
            if self._waiter_carrying == "garbage":
                yield from walk_to_tile(TRASH_TILE, "Dumping garbage first")
                if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                    return
                yield from do_work(0.4, "dump", "Dumping garbage")
                self._complete_dump_garbage()
                if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                    return

            candidates = [tb for tb in self._tables if tb.state == "waiting_order" and tb.customer is not None]
            if not candidates:
                self._episode_reward -= 0.5
                yield -0.5, 0, 0, False
                return
            target = min(candidates, key=lambda tb: tb.customer.patience)  # type: ignore[union-attr]
            self._last_target_table = target.table_id
            yield from walk_to_tile(TABLE_SERVICE_TILES[target.table_id], f"Walking to Table {target.table_id + 1}")
            if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                return
            if target.state != "waiting_order" or target.customer is None:
                return
            yield from do_work(0.8, "order", f"Taking order at Table {target.table_id + 1}")
            if target.state == "waiting_order" and target.customer is not None:
                self._complete_take_order(target)
                yield 0.0, 0, 0, False
            return

        # ---- 1: SERVE ----
        if act == ACTION_SERVE:
            if self._waiter_carrying == "garbage":
                yield from walk_to_tile(TRASH_TILE, "Dumping garbage first")
                if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                    return
                yield from do_work(0.4, "dump", "Dumping garbage")
                self._complete_dump_garbage()
                if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                    return

            target: Optional[Table] = None
            if self._waiter_carrying == "tray" and self._carrying_table_id is not None:
                cand = self._tables[self._carrying_table_id]
                if cand.state == "waiting_food" and cand.customer is not None:
                    target = cand
                else:
                    self._waiter_carrying = "empty"
                    self._carrying_table_id = None

            if target is None:
                waiting = [tb for tb in self._tables if tb.state == "waiting_food" and tb.customer is not None]
                if not waiting:
                    self._episode_reward -= 0.5
                    yield -0.5, 0, 0, False
                    return
                ready = [tb for tb in waiting if tb.food_ready]
                target = min(ready if ready else waiting, key=lambda tb: tb.customer.patience)  # type: ignore[union-attr]
                self._last_target_table = target.table_id

                yield from walk_to_tile(PICKUP_TILE, f"Walking to Kitchen Pickup (T{target.table_id + 1})")
                if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                    return

                while target.state == "waiting_food" and not target.food_ready and elapsed < MAX_MACRO_SECONDS and not self._is_done():
                    self._waiter_anim = "idle"
                    self._current_task_text = f"Waiting for dish (T{target.table_id + 1})"
                    tick_r, sv, ang, bo = self._advance_world_tick(working=False, walking=False)
                    elapsed += SIM_DT
                    yield tick_r, sv, ang, bo

                if self._is_done() or elapsed >= MAX_MACRO_SECONDS or target.state != "waiting_food":
                    return
                self._waiter_carrying = "tray"
                self._carrying_table_id = target.table_id

            self._last_target_table = target.table_id
            yield from walk_to_tile(TABLE_SERVICE_TILES[target.table_id], f"Delivering pizza to Table {target.table_id + 1}")
            if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                return
            if target.state == "waiting_food" and target.customer is not None:
                sv_r = self._complete_serve(target)
                self._episode_reward += sv_r
                yield sv_r, 1, 0, False
            else:
                self._waiter_carrying = "empty"
                self._carrying_table_id = None
            return

        # ---- 2: CLEAN (2-step chain: wipe dirty table -> carry garbage to trash can -> dump) ----
        if act == ACTION_CLEAN:
            if self._waiter_carrying != "garbage":
                if self._waiter_carrying == "tray":
                    self._waiter_carrying = "empty"
                    self._carrying_table_id = None

                dirty = [tb for tb in self._tables if tb.state == "dirty"]
                if not dirty and self.bin_full:
                    yield from walk_to_tile(TRASH_TILE, "Walking to Trash Can")
                    if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                        return
                    yield from do_work(2.0, "dump", "Emptying full Trash Can")
                    self._complete_empty_bin()
                    yield 0.0, 0, 0, False
                    return
                if not dirty:
                    self._episode_reward -= 0.5
                    yield -0.5, 0, 0, False
                    return

                target = dirty[0]
                self._last_target_table = target.table_id
                yield from walk_to_tile(TABLE_SERVICE_TILES[target.table_id], f"Walking to wipe Table {target.table_id + 1}")
                if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                    return
                if target.state != "dirty":
                    return
                yield from do_work(1.4, "wipe", f"Wiping Table {target.table_id + 1}")
                if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                    return
                if target.state == "dirty":
                    self._complete_wipe_table(target)

            yield from walk_to_tile(TRASH_TILE, "Carrying garbage to Trash Can")
            if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                return
            if self.bin_full:
                yield from do_work(2.0, "dump", "Emptying full Trash Can")
                if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                    return
                self._complete_empty_bin()
            yield from do_work(0.4, "dump", "Dumping garbage")
            self._complete_dump_garbage()
            yield 0.0, 0, 0, False
            return

        # ---- 3: REST (walk to rest area, sit until stamina >= 0.8 or 15s or urgent customer) ----
        if act == ACTION_REST:
            yield from walk_to_tile(REST_SEAT_TILE, "Walking to Staff Rest Area")
            if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                return
            self._waiter_path = []
            self._waiter_anim = "rest"
            self._current_task_text = "Resting at sofa (Zzz)"
            rest_elapsed = 0.0
            while (
                self._stamina < 0.80
                and rest_elapsed < 15.0
                and elapsed < MAX_MACRO_SECONDS
                and not self._is_done()
            ):
                if rest_elapsed >= 1.5 and self._min_active_patience() < 0.15:
                    break
                self._stamina = float(min(1.0, self._stamina + 0.14 * SIM_DT))
                tick_r, sv, ang, bo = self._advance_world_tick(working=False, walking=False, resting=True)
                rest_elapsed += SIM_DT
                elapsed += SIM_DT
                yield tick_r, sv, ang, bo
            self._waiter_anim = "idle"
            return

        # ---- 4: CALL HELPER (walk to service bell, ring it) ----
        if act == ACTION_CALL_HELPER:
            yield from walk_to_tile(BELL_TILE, "Walking to Service Bell")
            if self._is_done() or elapsed >= MAX_MACRO_SECONDS:
                return
            if self._helper_cooldown > 0.0 or self._helper_timer > 0.0:
                self._episode_reward -= 0.5
                yield -0.5, 0, 0, False
                return
            yield from do_work(0.4, "bell", "Ringing Service Bell!")
            cost_r = self._complete_ring_bell()
            self._episode_reward += cost_r
            yield cost_r, 0, 0, False
            return

    def _is_macro_feasible(self, action: int) -> bool:
        if action == ACTION_TAKE_ORDER:
            return any(tb.state == "waiting_order" and tb.customer is not None for tb in self._tables)
        if action == ACTION_SERVE:
            return any(tb.state == "waiting_food" and tb.customer is not None for tb in self._tables)
        if action == ACTION_CLEAN:
            return (
                self._waiter_carrying == "garbage"
                or any(tb.state == "dirty" for tb in self._tables)
                or self.bin_full
            )
        if action == ACTION_REST:
            return self._stamina < 0.78
        if action == ACTION_CALL_HELPER:
            return self._helper_cooldown <= 0.0 and self._helper_timer <= 0.0
        return False

    # ------------------------------------------------------------------
    # Real-time human play tick (WASD/Arrows + E interact + optional mouse A*)
    # ------------------------------------------------------------------
    def set_human_click_goal(self, col: int, row: int) -> None:
        """Optional mouse-click auto-walk using the same A* pathfinder."""
        goal = self.grid.nearest_walkable(col, row)
        start = (int(self._waiter_pos[0]), int(self._waiter_pos[1]))
        self._waiter_path = self.grid.find_path(start, goal)
        self._human_resting = False

    def get_nearby_prompt(self) -> Optional[str]:
        """Return floating interaction prompt above waiter if near an actionable station."""
        info = self._find_best_interaction()
        return info[1] if info is not None else None

    def _find_best_interaction(self) -> Optional[Tuple[str, str, Optional[int]]]:
        """Return (kind, prompt_text, table_id) for the nearest valid station within range."""
        wx, wy = self._waiter_pos
        best: Optional[Tuple[float, str, str, Optional[int]]] = None

        def consider(dist: float, kind: str, prompt: str, tid: Optional[int] = None) -> None:
            nonlocal best
            if dist <= self.INTERACT_RADIUS and (best is None or dist < best[0]):
                best = (dist, kind, prompt, tid)

        # 1. Tables
        for tb in self._tables:
            sx, sy = TABLE_SERVICE_TILES[tb.table_id][0] + 0.5, TABLE_SERVICE_TILES[tb.table_id][1] + 0.5
            cx, cy = TABLE_CENTERS[tb.table_id]
            d = min(math.hypot(wx - sx, wy - sy), math.hypot(wx - cx, wy - cy) - 0.5)
            if tb.state == "waiting_order" and self._waiter_carrying == "empty":
                consider(d, "take_order", f"E: Take order (Table {tb.table_id + 1})", tb.table_id)
            elif tb.state == "waiting_food" and self._waiter_carrying == "tray" and self._carrying_table_id == tb.table_id:
                consider(d, "deliver", f"E: Deliver pizza (Table {tb.table_id + 1})", tb.table_id)
            elif tb.state == "dirty" and self._waiter_carrying == "empty":
                consider(d, "wipe", f"E: Wipe Table {tb.table_id + 1}", tb.table_id)

        # 2. Kitchen pickup
        px, py = PICKUP_TILE[0] + 0.5, PICKUP_TILE[1] + 0.5
        d_pick = math.hypot(wx - px, wy - py)
        if self._waiter_carrying == "empty" and self.kitchen_ready_count > 0:
            consider(d_pick, "pickup", "E: Pick up pizza")

        # 3. Service bell
        bx, by = BELL_TILE[0] + 0.5, BELL_TILE[1] + 0.5
        d_bell = math.hypot(wx - bx, wy - by)
        if self._helper_cooldown <= 0.0 and self._helper_timer <= 0.0:
            consider(d_bell, "bell", "E: Ring bell (Call helper)")

        # 4. Trash can
        tx, ty = TRASH_TILE[0] + 0.5, TRASH_TILE[1] + 0.5
        d_trash = math.hypot(wx - tx, wy - ty)
        if self._waiter_carrying == "garbage" and not self.bin_full:
            consider(d_trash, "dump", "E: Dump garbage")
        elif self._waiter_carrying == "garbage" and self.bin_full:
            consider(d_trash, "empty_and_dump", "E: Empty bin & dump garbage")
        elif self._waiter_carrying == "empty" and self.bin_full:
            consider(d_trash, "empty_bin", "E: Empty full trash bin")

        # 5. Rest area
        rx, ry = REST_SEAT_TILE[0] + 0.5, REST_SEAT_TILE[1] + 0.5
        d_rest = math.hypot(wx - rx, wy - ry)
        if self._human_resting:
            consider(d_rest, "stop_rest", "WASD or E: Stand up")
        elif self._stamina < 0.95:
            consider(d_rest, "rest", "E: Sit and rest")

        if best is None:
            return None
        return best[1], best[2], best[3]

    def tick_human(
        self,
        move_dx: float,
        move_dy: float,
        interact_pressed: bool,
    ) -> Tuple[np.ndarray, float, bool, Dict, Optional[Dict]]:
        """Advance physical world by one SIM_DT=0.05s tick under direct human WASD+E control.

        Returns (state, reward, done, info, completed_task_or_None).
        """
        if self._is_done():
            return self._get_state(), 0.0, True, self._make_info(0, 0, False), None

        completed_task: Optional[Dict] = None
        extra_r = 0.0
        extra_served = 0

        moving_input = abs(move_dx) > 1e-3 or abs(move_dy) > 1e-3
        if moving_input:
            self._waiter_path = []
            if self._human_resting:
                # Finish resting task if rested meaningfully (>= 0.8s)
                if self._human_rest_elapsed >= 0.8 and self._human_task_start_state is not None:
                    completed_task = {
                        "state": self._human_task_start_state.copy(),
                        "action": ACTION_REST,
                        "reward": float(self._human_task_reward_acc),
                    }
                self._human_resting = False
                self._human_rest_elapsed = 0.0
                self._human_task_start_state = None
                self._human_task_reward_acc = 0.0
                self._human_task_macro = None

        # Handle ongoing timed interaction (wipe / order / dump / empty_bin / bell)
        if self._human_busy_kind is not None:
            self._human_busy_timer -= SIM_DT
            tick_r, sv, ang, bo = self._advance_world_tick(working=True, walking=False)
            self._human_task_reward_acc += tick_r

            if self._human_busy_timer <= 0.0:
                kind = self._human_busy_kind
                tid = self._human_busy_table
                self._human_busy_kind = None
                self._human_busy_table = None
                self._waiter_anim = "idle"

                if kind == "take_order" and tid is not None:
                    tb = self._tables[tid]
                    if tb.state == "waiting_order" and tb.customer is not None:
                        self._complete_take_order(tb)
                        completed_task = {
                            "state": self._human_task_start_state.copy() if self._human_task_start_state is not None else self._get_state(),
                            "action": ACTION_TAKE_ORDER,
                            "reward": float(self._human_task_reward_acc),
                        }
                        self._human_task_start_state = None
                        self._human_task_reward_acc = 0.0
                elif kind == "wipe" and tid is not None:
                    tb = self._tables[tid]
                    if tb.state == "dirty":
                        self._complete_wipe_table(tb)
                        self._current_task_text = "Carry garbage bag to Trash Can"
                elif kind == "dump":
                    self._complete_dump_garbage()
                    completed_task = {
                        "state": self._human_task_start_state.copy() if self._human_task_start_state is not None else self._get_state(),
                        "action": ACTION_CLEAN,
                        "reward": float(self._human_task_reward_acc),
                    }
                    self._human_task_start_state = None
                    self._human_task_reward_acc = 0.0
                elif kind == "empty_and_dump":
                    self._complete_empty_bin()
                    self._complete_dump_garbage()
                    completed_task = {
                        "state": self._human_task_start_state.copy() if self._human_task_start_state is not None else self._get_state(),
                        "action": ACTION_CLEAN,
                        "reward": float(self._human_task_reward_acc),
                    }
                    self._human_task_start_state = None
                    self._human_task_reward_acc = 0.0
                elif kind == "empty_bin":
                    self._complete_empty_bin()
                    self._current_task_text = "Trash Can emptied!"
                elif kind == "bell":
                    cost_r = self._complete_ring_bell()
                    extra_r += cost_r
                    self._episode_reward += cost_r
                    completed_task = {
                        "state": self._human_task_start_state.copy() if self._human_task_start_state is not None else self._get_state(),
                        "action": ACTION_CALL_HELPER,
                        "reward": float(self._human_task_reward_acc + cost_r),
                    }
                    self._human_task_start_state = None
                    self._human_task_reward_acc = 0.0

            return (
                self._get_state(),
                float(tick_r + extra_r),
                self._is_done(),
                self._make_info(sv + extra_served, ang, bo),
                completed_task,
            )

        # Handle resting state
        if self._human_resting:
            if interact_pressed or self._stamina >= 0.90:
                if self._human_rest_elapsed >= 0.8 and self._human_task_start_state is not None:
                    completed_task = {
                        "state": self._human_task_start_state.copy(),
                        "action": ACTION_REST,
                        "reward": float(self._human_task_reward_acc),
                    }
                self._human_resting = False
                self._human_rest_elapsed = 0.0
                self._human_task_start_state = None
                self._human_task_reward_acc = 0.0
                self._waiter_anim = "idle"
                self._current_task_text = "Standing up"
            else:
                self._waiter_anim = "rest"
                self._current_task_text = "Resting at sofa (Zzz)"
                self._stamina = float(min(1.0, self._stamina + 0.14 * SIM_DT))
                self._human_rest_elapsed += SIM_DT
                tick_r, sv, ang, bo = self._advance_world_tick(working=False, walking=False, resting=True)
                self._human_task_reward_acc += tick_r
                return self._get_state(), float(tick_r), self._is_done(), self._make_info(sv, ang, bo), None

        # Check E interaction trigger
        if interact_pressed:
            hit = self._find_best_interaction()
            if hit is not None:
                kind, _, tid = hit
                if kind == "take_order" and tid is not None:
                    self._human_busy_kind = "take_order"
                    self._human_busy_timer = 1.0
                    self._human_busy_table = tid
                    self._waiter_anim = "order"
                    self._current_task_text = f"Taking order (Table {tid + 1})"
                    self._human_task_start_state = self._get_state()
                    self._human_task_reward_acc = 0.0
                elif kind == "pickup":
                    ready = [tb for tb in self._tables if tb.state == "waiting_food" and tb.food_ready and tb.customer is not None]
                    if ready:
                        target = min(ready, key=lambda tb: tb.customer.patience)  # type: ignore[union-attr]
                        self._waiter_carrying = "tray"
                        self._carrying_table_id = target.table_id
                        self._current_task_text = f"Deliver pizza to Table {target.table_id + 1}"
                        self._human_task_start_state = self._get_state()
                        self._human_task_reward_acc = 0.0
                elif kind == "deliver" and tid is not None:
                    tb = self._tables[tid]
                    if tb.state == "waiting_food" and tb.customer is not None:
                        sv_r = self._complete_serve(tb)
                        extra_r += sv_r
                        extra_served += 1
                        self._episode_reward += sv_r
                        completed_task = {
                            "state": self._human_task_start_state.copy() if self._human_task_start_state is not None else self._get_state(),
                            "action": ACTION_SERVE,
                            "reward": float(self._human_task_reward_acc + sv_r),
                        }
                        self._human_task_start_state = None
                        self._human_task_reward_acc = 0.0
                        self._current_task_text = f"Served Table {tid + 1}!"
                elif kind == "wipe" and tid is not None:
                    self._human_busy_kind = "wipe"
                    self._human_busy_timer = 1.5
                    self._human_busy_table = tid
                    self._waiter_anim = "wipe"
                    self._current_task_text = f"Wiping Table {tid + 1}"
                    self._human_task_start_state = self._get_state()
                    self._human_task_reward_acc = 0.0
                elif kind == "dump":
                    self._human_busy_kind = "dump"
                    self._human_busy_timer = 0.5
                    self._waiter_anim = "dump"
                    self._current_task_text = "Dumping garbage"
                elif kind == "empty_and_dump":
                    self._human_busy_kind = "empty_and_dump"
                    self._human_busy_timer = 2.0
                    self._waiter_anim = "dump"
                    self._current_task_text = "Emptying bin & dumping garbage"
                elif kind == "empty_bin":
                    self._human_busy_kind = "empty_bin"
                    self._human_busy_timer = 2.0
                    self._waiter_anim = "dump"
                    self._current_task_text = "Emptying full Trash Can"
                elif kind == "bell":
                    self._human_busy_kind = "bell"
                    self._human_busy_timer = 0.4
                    self._waiter_anim = "bell"
                    self._current_task_text = "Ringing Service Bell"
                    self._human_task_start_state = self._get_state()
                    self._human_task_reward_acc = 0.0
                elif kind == "rest":
                    self._waiter_pos[0] = REST_SEAT_TILE[0] + 0.5
                    self._waiter_pos[1] = REST_SEAT_TILE[1] + 0.5
                    self._human_resting = True
                    self._human_rest_elapsed = 0.0
                    self._waiter_anim = "rest"
                    self._current_task_text = "Resting at sofa (Zzz)"
                    self._human_task_start_state = self._get_state()
                    self._human_task_reward_acc = 0.0

        # Free walking (WASD / arrows or click-to-walk A*)
        walked = False
        if moving_input:
            mag = math.hypot(move_dx, move_dy)
            ux, uy = move_dx / mag, move_dy / mag
            spd = self._effective_waiter_speed()
            nx = self._waiter_pos[0] + ux * spd * SIM_DT
            ny = self._waiter_pos[1] + uy * spd * SIM_DT
            # Axis-separated collision for smooth wall sliding
            if self.grid.is_pos_walkable(nx, self._waiter_pos[1]):
                self._waiter_pos[0] = nx
                walked = True
            if self.grid.is_pos_walkable(self._waiter_pos[0], ny):
                self._waiter_pos[1] = ny
                walked = True
            self._update_facing(ux, uy)
            self._waiter_anim = "walk" if walked else "idle"
            if walked:
                self._waiter_walk_phase += SIM_DT * spd * 2.5
                self._current_task_text = (
                    f"Carrying pizza (T{self._carrying_table_id + 1})"
                    if self._waiter_carrying == "tray" and self._carrying_table_id is not None
                    else ("Carrying garbage to Trash Can" if self._waiter_carrying == "garbage" else "Walking")
                )
        elif self._waiter_path:
            gx, gy = self._waiter_path[-1][0] + 0.5, self._waiter_path[-1][1] + 0.5
            arrived = self._move_waiter_along_path(gx, gy)
            walked = not arrived
            if arrived:
                self._waiter_anim = "idle"
                self._current_task_text = "Arrived"
        else:
            self._waiter_anim = "idle"
            if self._waiter_carrying == "empty":
                self._current_task_text = "Standing (WASD to move, E to interact)"

        tick_r, sv, ang, bo = self._advance_world_tick(working=False, walking=walked)
        if self._human_task_start_state is not None:
            self._human_task_reward_acc += tick_r

        return (
            self._get_state(),
            float(tick_r + extra_r),
            self._is_done(),
            self._make_info(sv + extra_served, ang, bo),
            completed_task,
        )

    # ------------------------------------------------------------------
    # Internal physics & world tick
    # ------------------------------------------------------------------
    def _effective_waiter_speed(self) -> float:
        return self.WAITER_BASE_SPEED * (0.62 if self._stamina < 0.30 else 1.0)

    def _update_facing(self, dx: float, dy: float) -> None:
        if abs(dx) >= abs(dy):
            self._waiter_facing = "right" if dx >= 0 else "left"
        else:
            self._waiter_facing = "down" if dy >= 0 else "up"

    def _move_waiter_along_path(self, final_x: float, final_y: float) -> bool:
        """Advance waiter along self._waiter_path by one SIM_DT tick. Returns True when arrived."""
        spd = self._effective_waiter_speed()
        step_dist = spd * SIM_DT

        while step_dist > 1e-6:
            if self._waiter_path:
                tx, ty = self._waiter_path[0][0] + 0.5, self._waiter_path[0][1] + 0.5
            else:
                tx, ty = final_x, final_y
            dx, dy = tx - self._waiter_pos[0], ty - self._waiter_pos[1]
            dist = math.hypot(dx, dy)
            if dist <= step_dist + 1e-4:
                self._waiter_pos[0], self._waiter_pos[1] = tx, ty
                step_dist -= dist
                if self._waiter_path:
                    self._waiter_path.pop(0)
                else:
                    self._waiter_anim = "idle"
                    return True
            else:
                ux, uy = dx / dist, dy / dist
                self._waiter_pos[0] += ux * step_dist
                self._waiter_pos[1] += uy * step_dist
                self._update_facing(ux, uy)
                self._waiter_anim = "walk"
                self._waiter_walk_phase += SIM_DT * spd * 2.5
                return False

        if not self._waiter_path and math.hypot(final_x - self._waiter_pos[0], final_y - self._waiter_pos[1]) < 0.1:
            self._waiter_anim = "idle"
            return True
        return False

    def _complete_take_order(self, tb: Table) -> None:
        tb.state = "waiting_food"
        delay = 1.6 if self._stock >= 0.25 else (2.5 + (0.25 - self._stock) * 18.0)
        tb.cook_timer = float(delay)
        tb.food_ready = tb.cook_timer <= 0.0

    def _complete_serve(self, tb: Table) -> float:
        tip = 0
        if tb.customer is not None:
            tip = int(round(COIN_TIP_MAX * tb.customer.normalized_patience))
        tb.state = "eating"
        tb.food_ready = False
        tb.eat_timer = float(self._rng.uniform(9.0, 13.0))
        self._waiter_carrying = "empty"
        self._carrying_table_id = None
        self._total_served += 1
        self._record_ledger("Served customers", 1, COIN_SERVED)
        if tip > 0:
            self._record_ledger("Tips", 1, tip)
        self._stock = float(np.clip(self._stock - 0.075, 0.0, 1.0))
        return float(COIN_SERVED)

    def _complete_wipe_table(self, tb: Table) -> None:
        tb.state = "free"
        tb.customer = None
        tb.food_ready = False
        self._waiter_carrying = "garbage"
        self._carrying_table_id = None

    def _complete_dump_garbage(self) -> None:
        self._waiter_carrying = "empty"
        self._carrying_table_id = None
        if self.bin_full:
            self._record_ledger("Trash overflow", 1, -COIN_TRASH_OVERFLOW)
        else:
            self._cleanliness = float(np.clip(self._cleanliness + 0.24, 0.0, 1.0))
            self._record_ledger("Tables cleaned", 1, COIN_CLEAN_DUMP)
            garb_mult = 1.0 + DIFF_GARBAGE_PER_LEVEL * self._difficulty
            self._trash_level = float(min(1.0, self._trash_level + 0.34 * garb_mult))

    def _complete_empty_bin(self) -> None:
        self._trash_level = 0.0
        self._cleanliness = float(np.clip(self._cleanliness + 0.10, 0.0, 1.0))

    def _complete_ring_bell(self) -> float:
        self._helper_timer = self.HELPER_DURATION
        self._helper_cooldown = self.HELPER_COOLDOWN
        self._helper_pos = [HELPER_SPAWN[0], HELPER_SPAWN[1]]
        self._helper_action_cd = 0.3
        self._record_ledger("Helper called", 1, -COIN_HELPER)
        return -self.HELPER_COST

    def _advance_world_tick(
        self,
        working: bool,
        walking: bool,
        resting: bool = False,
    ) -> Tuple[float, int, int, bool]:
        """Advance continuous world state by one SIM_DT=0.05s tick."""
        self._game_time += SIM_DT
        reward = 0.0
        served = 0
        angry_left = 0
        burnout = False

        # 1. Stamina drain from walking & working (scaled by difficulty)
        if not resting:
            drain_mult = 1.0 + DIFF_STAMINA_DRAIN_PER_LEVEL * self._difficulty
            drain = ((0.014 if walking else 0.0) + (0.040 if working else 0.0)) * drain_mult
            if drain > 0.0:
                self._stamina = float(max(0.0, self._stamina - drain * SIM_DT))

        # 2. Burnout check -> collapse ends the day (STAMINA_DEPLETED)
        if self._stamina <= 0.0:
            burnout = True
            self._total_burnouts += 1
            reward -= 20.0
            self._record_ledger("Stamina collapse", 1, -COIN_COLLAPSE)
            if self._end_reason is None:
                self._end_reason = END_REASON_STAMINA

        # 3. Helper NPC autonomous movement & assistance
        if self._helper_timer > 0.0:
            h_sv = self._tick_helper()
            if h_sv > 0:
                served += h_sv
                reward += 10.0 * h_sv
            self._helper_timer = max(0.0, self._helper_timer - SIM_DT)
        if self._helper_cooldown > 0.0:
            self._helper_cooldown = max(0.0, self._helper_cooldown - SIM_DT)

        # 4. Kitchen cooking timers
        for tb in self._tables:
            if tb.state == "waiting_food" and not tb.food_ready:
                tb.cook_timer = max(0.0, tb.cook_timer - SIM_DT)
                if tb.cook_timer <= 0.0:
                    tb.food_ready = True

        # 5. Eating timers -> customer stands up & walks out, table becomes dirty
        for tb in self._tables:
            if tb.state == "eating":
                tb.eat_timer -= SIM_DT
                if tb.eat_timer <= 0.0:
                    if tb.customer is not None:
                        cust = tb.customer
                        cust.visual_state = "leaving"
                        cust.target_pos = [DOOR_ENTRY_TILE[0] + 0.5, DOOR_ENTRY_TILE[1] + 0.5]
                        self._leaving_customers.append(cust)
                    tb.customer = None
                    tb.state = "dirty"
                    tb.eat_timer = 0.0
                    tb.food_ready = False

        # 6. Seat queued customers
        self._seat_from_queue(instant=False)

        # 7. Customer arrivals & spontaneous rush hour (from Day 3+)
        if self._difficulty >= DIFF_RUSH_START_DAY - 1 and self._rush_timer <= 0.0:
            rush_prob = DIFF_RUSH_PROB_PER_SEC_PER_LEVEL * (self._difficulty - 1) * SIM_DT
            if self._rng.random() < rush_prob:
                self._rush_timer = DIFF_RUSH_DURATION

        arrival_mult = 1.0 + DIFF_ARRIVAL_PER_LEVEL * self._difficulty
        arrival_rate = (0.28 if self._rush_timer > 0.0 else 0.115) * arrival_mult
        if self._rush_timer > 0.0:
            self._rush_timer = max(0.0, self._rush_timer - SIM_DT)
        if len(self._queue) < self.MAX_QUEUE and self._rng.random() < arrival_rate * SIM_DT:
            self._spawn_customer(instant_seat=False)
            self._seat_from_queue(instant=False)

        # 8. Patience decay (in game seconds)
        decay_rate = 1.0 + (0.35 if self._cleanliness < 0.35 else 0.0)
        for tb in self._tables:
            if tb.customer is not None and tb.state in ("waiting_order", "waiting_food"):
                tb.customer.patience -= decay_rate * SIM_DT
                if tb.customer.patience <= 0.0:
                    cust = tb.customer
                    cust.visual_state = "leaving"
                    cust.target_pos = [DOOR_ENTRY_TILE[0] + 0.5, DOOR_ENTRY_TILE[1] + 0.5]
                    self._leaving_customers.append(cust)
                    tb.customer = None
                    tb.state = "free"
                    tb.cook_timer = 0.0
                    tb.food_ready = False
                    if self._carrying_table_id == tb.table_id:
                        self._waiter_carrying = "empty"
                        self._carrying_table_id = None
                    angry_left += 1

        new_q: List[Customer] = []
        for cust in self._queue:
            cust.patience -= 0.70 * decay_rate * SIM_DT
            if cust.patience <= 0.0:
                cust.visual_state = "leaving"
                cust.target_pos = [DOOR_ENTRY_TILE[0] + 0.5, DOOR_ENTRY_TILE[1] + 0.5]
                self._leaving_customers.append(cust)
                angry_left += 1
            else:
                new_q.append(cust)
        self._queue = new_q

        if angry_left > 0:
            self._total_angry += angry_left
            reward -= 15.0 * angry_left
            self._record_ledger("Angry leaves", angry_left, -COIN_ANGRY * angry_left)
            if self._total_angry >= MAX_ANGRY_LEAVES and self._end_reason is None:
                self._end_reason = END_REASON_ANGRY

        self._seat_from_queue(instant=False)

        # 9. Update customer visual walking animations
        self._tick_customer_visuals()

        # 10. Cleanliness & stock drift + dirty fine + health-inspector shutdown
        n_dirty = sum(1 for tb in self._tables if tb.state == "dirty")
        clean_drop = (0.0045 * n_dirty + (0.010 if self.bin_full else 0.0)) * SIM_DT
        if clean_drop > 0.0:
            self._cleanliness = float(max(0.0, self._cleanliness - clean_drop))
        self._stock = float(min(1.0, self._stock + 0.014 * SIM_DT))

        if self._cleanliness < DIRTY_FINE_THRESHOLD:
            self._dirty_fine_seconds += SIM_DT
            if self._dirty_fine_seconds >= DIRTY_FINE_SECONDS:
                self._dirty_fine_seconds -= DIRTY_FINE_SECONDS
                self._record_ledger("Dirty fine", 1, -COIN_DIRTY_FINE)
        else:
            self._dirty_fine_seconds = 0.0

        if self._cleanliness < DIRTY_SHUTDOWN_THRESHOLD:
            self._dirty_low_seconds += SIM_DT
            if self._dirty_low_seconds >= DIRTY_SHUTDOWN_SECONDS and self._end_reason is None:
                self._end_reason = END_REASON_DIRTY
        else:
            self._dirty_low_seconds = 0.0

        # 11. Continuous time reward
        reward += (-0.02 + 0.05 * self._cleanliness) * SIM_DT
        self._episode_reward += reward

        # 12. Check TIME_UP if no failure already ended the day
        self._finalize_day_if_needed()
        return reward, served, angry_left, burnout

    def _tick_helper(self) -> int:
        """Move helper NPC toward urgent task and serve/clean automatically."""
        self._helper_action_cd = max(0.0, self._helper_action_cd - SIM_DT)

        ready = [
            tb for tb in self._tables
            if tb.state == "waiting_food" and tb.food_ready and tb.customer is not None
            and not (self._waiter_carrying == "tray" and self._carrying_table_id == tb.table_id)
        ]
        dirty = [tb for tb in self._tables if tb.state == "dirty"]
        waiting_order = [tb for tb in self._tables if tb.state == "waiting_order" and tb.customer is not None]

        target_pos = [HELPER_SPAWN[0], HELPER_SPAWN[1]]
        task_kind: Optional[str] = None
        target_tb: Optional[Table] = None

        if ready:
            target_tb = min(ready, key=lambda tb: tb.customer.patience)  # type: ignore[union-attr]
            tx, ty = TABLE_SERVICE_TILES[target_tb.table_id]
            target_pos = [tx + 0.5, ty + 0.5]
            task_kind = "serve"
        elif dirty:
            target_tb = dirty[0]
            tx, ty = TABLE_SERVICE_TILES[target_tb.table_id]
            target_pos = [tx + 0.5, ty + 0.5]
            task_kind = "clean"
        elif waiting_order:
            target_tb = min(waiting_order, key=lambda tb: tb.customer.patience)  # type: ignore[union-attr]
            tx, ty = TABLE_SERVICE_TILES[target_tb.table_id]
            target_pos = [tx + 0.5, ty + 0.5]
            task_kind = "order"

        dx = target_pos[0] - self._helper_pos[0]
        dy = target_pos[1] - self._helper_pos[1]
        dist = math.hypot(dx, dy)
        step = self.HELPER_SPEED * SIM_DT
        if dist > step:
            self._helper_pos[0] += (dx / dist) * step
            self._helper_pos[1] += (dy / dist) * step
            self._helper_facing = ("right" if dx >= 0 else "left") if abs(dx) >= abs(dy) else ("down" if dy >= 0 else "up")
            self._helper_walk_phase += SIM_DT * self.HELPER_SPEED * 2.5
            return 0

        self._helper_pos[0], self._helper_pos[1] = target_pos[0], target_pos[1]
        if self._helper_action_cd > 0.0 or target_tb is None:
            return 0

        self._helper_action_cd = 2.2
        if task_kind == "serve" and target_tb.state == "waiting_food":
            tip = 0
            if target_tb.customer is not None:
                tip = int(round(COIN_TIP_MAX * target_tb.customer.normalized_patience))
            target_tb.state = "eating"
            target_tb.food_ready = False
            target_tb.eat_timer = float(self._rng.uniform(9.0, 13.0))
            self._total_served += 1
            self._record_ledger("Served customers", 1, COIN_SERVED)
            if tip > 0:
                self._record_ledger("Tips", 1, tip)
            self._stock = float(np.clip(self._stock - 0.075, 0.0, 1.0))
            return 1
        if task_kind == "clean" and target_tb.state == "dirty":
            target_tb.state = "free"
            target_tb.customer = None
            self._cleanliness = float(np.clip(self._cleanliness + 0.16, 0.0, 1.0))
            return 0
        if task_kind == "order" and target_tb.state == "waiting_order":
            self._complete_take_order(target_tb)
            return 0
        return 0

    def _tick_customer_visuals(self) -> None:
        spd = 2.8 * SIM_DT
        for tb in self._tables:
            c = tb.customer
            if c is None:
                continue
            sx, sy = TABLE_SEAT_POS[tb.table_id]
            dx, dy = sx - c.pos[0], sy - c.pos[1]
            dist = math.hypot(dx, dy)
            if dist > spd:
                c.pos[0] += (dx / dist) * spd
                c.pos[1] += (dy / dist) * spd
                c.facing = "right" if dx >= 0 else "left"
                c.walk_phase += SIM_DT * 6.5
                c.visual_state = "walking_in"
            else:
                c.pos[0], c.pos[1] = sx, sy
                c.facing = "down"
                c.visual_state = "seated"

        for idx, c in enumerate(self._queue):
            qx, qy = QUEUE_TILES[min(idx, len(QUEUE_TILES) - 1)]
            tx, ty = qx + 0.5, qy + 0.5
            dx, dy = tx - c.pos[0], ty - c.pos[1]
            dist = math.hypot(dx, dy)
            if dist > spd:
                c.pos[0] += (dx / dist) * spd
                c.pos[1] += (dy / dist) * spd
                c.walk_phase += SIM_DT * 6.0
            else:
                c.pos[0], c.pos[1] = tx, ty
                c.facing = "right"

        still_leaving: List[Customer] = []
        for c in self._leaving_customers:
            dx, dy = c.target_pos[0] - c.pos[0], c.target_pos[1] - c.pos[1]
            dist = math.hypot(dx, dy)
            if dist > spd + 0.15:
                c.pos[0] += (dx / dist) * spd
                c.pos[1] += (dy / dist) * spd
                c.facing = "left" if dx < 0 else "right"
                c.walk_phase += SIM_DT * 6.5
                still_leaving.append(c)
        self._leaving_customers = still_leaving

    def _spawn_customer(self, instant_seat: bool = False) -> None:
        if len(self._queue) >= self.MAX_QUEUE:
            return
        pat_mult = max(0.55, 1.0 - DIFF_PATIENCE_PER_LEVEL * self._difficulty)
        max_p = float(self._rng.uniform(44.0, 56.0) * pat_mult)
        q_idx = min(len(self._queue), len(QUEUE_TILES) - 1)
        qx, qy = QUEUE_TILES[q_idx]
        start_pos = [qx + 0.5, qy + 0.5] if instant_seat else [DOOR_ENTRY_TILE[0] + 0.2, DOOR_ENTRY_TILE[1] + 0.5]
        cust = Customer(
            customer_id=self._next_customer_id,
            patience=max_p,
            max_patience=max_p,
            color_idx=int(self._rng.integers(0, 6)),
            hair_idx=int(self._rng.integers(0, 4)),
            skin_idx=int(self._rng.integers(0, 4)),
            dish_type=int(self._rng.integers(0, 3)),
            pos=start_pos,
            target_pos=[qx + 0.5, qy + 0.5],
        )
        self._next_customer_id += 1
        self._queue.append(cust)

    def _seat_from_queue(self, instant: bool = False) -> None:
        for tb in self._tables:
            if tb.state == "free" and self._queue:
                cust = self._queue.pop(0)
                sx, sy = TABLE_SEAT_POS[tb.table_id]
                if instant:
                    cust.pos = [sx, sy]
                    cust.visual_state = "seated"
                else:
                    cust.visual_state = "walking_in"
                cust.target_pos = [sx, sy]
                tb.customer = cust
                tb.state = "waiting_order"
                tb.cook_timer = 0.0
                tb.food_ready = False
                tb.eat_timer = 0.0

    def _min_active_patience(self) -> float:
        active_patiences: List[float] = [
            tb.customer.normalized_patience
            for tb in self._tables
            if tb.customer is not None and tb.state in ("waiting_order", "waiting_food")
        ]
        active_patiences.extend(c.normalized_patience for c in self._queue)
        return min(active_patiences) if active_patiences else 1.0

    def _get_state(self) -> np.ndarray:
        n_waiting_order = sum(1 for tb in self._tables if tb.state == "waiting_order")
        n_waiting_food = sum(1 for tb in self._tables if tb.state == "waiting_food")
        n_dirty = sum(1 for tb in self._tables if tb.state == "dirty")
        n_free = sum(1 for tb in self._tables if tb.state == "free")
        min_patience = self._min_active_patience()

        state = np.array(
            [
                self._stamina,
                self._cleanliness,
                self._stock,
                n_waiting_order / self.NUM_TABLES,
                n_waiting_food / self.NUM_TABLES,
                n_dirty / self.NUM_TABLES,
                min_patience,
                len(self._queue) / self.MAX_QUEUE,
                n_free / self.NUM_TABLES,
            ],
            dtype=np.float32,
        )
        return np.clip(state, 0.0, 1.0).astype(np.float32)

    def get_priority_tables(self) -> List[int]:
        """Return up to 3 table IDs ordered by urgency for UI priority badges (1-3)."""
        scored: List[Tuple[float, int]] = []
        for tb in self._tables:
            if tb.state == "waiting_food" and tb.customer is not None:
                scored.append((tb.customer.normalized_patience * 0.8, tb.table_id))
            elif tb.state == "waiting_order" and tb.customer is not None:
                scored.append((tb.customer.normalized_patience * 0.9, tb.table_id))
            elif tb.state == "dirty":
                scored.append((0.75, tb.table_id))
        scored.sort(key=lambda item: item[0])
        return [tid for _, tid in scored[:3]]

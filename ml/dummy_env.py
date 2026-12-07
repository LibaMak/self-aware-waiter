"""Fast, deterministic standalone DummyEnv implementing the shared RestaurantEnv contract."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

N_STATE: int = 9
N_ACTIONS: int = 5
EPISODE_LEN: int = 300


class DummyEnv:
    """Lightweight restaurant simulator matching env/restaurant_env.py contract."""

    N_STATE: int = N_STATE
    N_ACTIONS: int = N_ACTIONS
    EPISODE_LEN: int = EPISODE_LEN

    NUM_TABLES: int = 4
    MAX_QUEUE: int = 6

    def __init__(self, seed: Optional[int] = None) -> None:
        self._initial_seed: Optional[int] = seed
        self._rng: np.random.Generator = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self._initial_seed = seed
            self._rng = np.random.default_rng(seed)
        elif self._initial_seed is not None:
            self._rng = np.random.default_rng(self._initial_seed)
        else:
            self._rng = np.random.default_rng()

        self._t: int = 0
        self._stamina: float = 1.0
        self._cleanliness: float = 1.0
        self._stock: float = 1.0

        # Table states: 0=free, 1=waiting_order, 2=waiting_food, 3=eating, 4=dirty
        self._table_state: List[int] = [0] * self.NUM_TABLES
        self._table_patience: List[float] = [0.0] * self.NUM_TABLES
        self._table_max_patience: List[float] = [1.0] * self.NUM_TABLES
        self._table_cook: List[int] = [0] * self.NUM_TABLES
        self._table_eat: List[int] = [0] * self.NUM_TABLES

        # Queue entries: list of [patience, max_patience]
        self._queue: List[List[float]] = []

        self._rush_timer: int = 0
        self._helper_timer: int = 0
        self._helper_cooldown: int = 0

        self._total_served: int = 0
        self._total_angry: int = 0

        # Seed 2 initial customers
        for _ in range(2):
            self._spawn_customer()
        self._seat_from_queue()
        return self._get_state()

    def trigger_rush(self, duration: int = 40) -> None:
        self._rush_timer = max(self._rush_timer, int(max(0, duration)))

    def set_stamina(self, v: float) -> None:
        self._stamina = float(np.clip(v, 0.0, 1.0))

    def set_stock(self, v: float) -> None:
        self._stock = float(np.clip(v, 0.0, 1.0))

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        self._t += 1
        reward = 0.0
        served = 0
        angry_left = 0
        burnout = False

        act = int(action) if isinstance(action, (int, np.integer)) else -1

        # 1. Waiter action
        if act == 0:  # Take order
            candidates = [i for i in range(self.NUM_TABLES) if self._table_state[i] == 1]
            if not candidates:
                reward -= 0.5
            else:
                idx = min(candidates, key=lambda i: self._table_patience[i])
                self._table_state[idx] = 2
                self._table_cook[idx] = 0 if self._stock >= 0.25 else int(np.ceil((0.25 - self._stock) * 16.0))
                self._stamina = max(0.0, self._stamina - 0.08)

        elif act == 1:  # Serve
            waiting = [i for i in range(self.NUM_TABLES) if self._table_state[i] == 2]
            if not waiting:
                reward -= 0.5
            else:
                ready = [i for i in waiting if self._table_cook[i] <= 0]
                if ready:
                    idx = min(ready, key=lambda i: self._table_patience[i])
                    self._table_state[idx] = 3
                    self._table_eat[idx] = int(self._rng.integers(5, 9))
                    served += 1
                    self._total_served += 1
                    reward += 10.0
                    self._stock = max(0.0, self._stock - 0.085)
                    self._stamina = max(0.0, self._stamina - 0.09)
                else:
                    idx = min(waiting, key=lambda i: self._table_patience[i])
                    self._table_cook[idx] = max(0, self._table_cook[idx] - 1)
                    self._stamina = max(0.0, self._stamina - 0.025)

        elif act == 2:  # Clean
            dirty = [i for i in range(self.NUM_TABLES) if self._table_state[i] == 4]
            if not dirty:
                reward -= 0.5
            else:
                idx = dirty[0]
                self._table_state[idx] = 0
                self._cleanliness = min(1.0, self._cleanliness + 0.18)
                self._stamina = max(0.0, self._stamina - 0.10)

        elif act == 3:  # Rest
            if self._stamina >= 0.98:
                reward -= 0.5
            else:
                self._stamina = min(1.0, self._stamina + 0.28)

        elif act == 4:  # Call helper
            if self._helper_cooldown > 0 or self._helper_timer > 0:
                reward -= 0.5
            else:
                self._helper_timer = 5
                self._helper_cooldown = 20
                reward -= 3.0
        else:
            reward -= 0.5

        # 2. Burnout check
        if self._stamina <= 0.0:
            burnout = True
            reward -= 20.0
            self._stamina = 0.3

        # 3. Helper automatic action
        if self._helper_timer > 0:
            ready = [i for i in range(self.NUM_TABLES) if self._table_state[i] == 2 and self._table_cook[i] <= 0]
            dirty = [i for i in range(self.NUM_TABLES) if self._table_state[i] == 4]
            waiting_order = [i for i in range(self.NUM_TABLES) if self._table_state[i] == 1]
            if ready:
                idx = min(ready, key=lambda i: self._table_patience[i])
                self._table_state[idx] = 3
                self._table_eat[idx] = int(self._rng.integers(5, 9))
                served += 1
                self._total_served += 1
                reward += 10.0
                self._stock = max(0.0, self._stock - 0.085)
            elif dirty:
                idx = dirty[0]
                self._table_state[idx] = 0
                self._cleanliness = min(1.0, self._cleanliness + 0.18)
            elif waiting_order:
                idx = min(waiting_order, key=lambda i: self._table_patience[i])
                self._table_state[idx] = 2
                self._table_cook[idx] = 0 if self._stock >= 0.25 else int(np.ceil((0.25 - self._stock) * 16.0))
            self._helper_timer -= 1

        if self._helper_cooldown > 0:
            self._helper_cooldown -= 1

        # 4. Tick cooking & eating timers
        for i in range(self.NUM_TABLES):
            if self._table_state[i] == 2 and self._table_cook[i] > 0:
                self._table_cook[i] -= 1
            elif self._table_state[i] == 3:
                self._table_eat[i] -= 1
                if self._table_eat[i] <= 0:
                    self._table_state[i] = 4

        # 5. Seat from queue
        self._seat_from_queue()

        # 6. Arrivals
        arrival_prob = 0.45 if self._rush_timer > 0 else 0.22
        if self._rush_timer > 0:
            self._rush_timer -= 1
        if len(self._queue) < self.MAX_QUEUE and self._rng.random() < arrival_prob:
            self._spawn_customer()
            self._seat_from_queue()

        # 7. Patience decay
        decay = 1.0 + (0.35 if self._cleanliness < 0.35 else 0.0)
        for i in range(self.NUM_TABLES):
            if self._table_state[i] in (1, 2):
                self._table_patience[i] -= decay
                if self._table_patience[i] <= 0.0:
                    self._table_state[i] = 0
                    self._table_cook[i] = 0
                    angry_left += 1

        new_queue: List[List[float]] = []
        for entry in self._queue:
            entry[0] -= 0.75 * decay
            if entry[0] <= 0.0:
                angry_left += 1
            else:
                new_queue.append(entry)
        self._queue = new_queue

        if angry_left > 0:
            self._total_angry += angry_left
            reward -= 15.0 * angry_left

        self._seat_from_queue()

        # 8. External factor drift
        n_dirty = sum(1 for st in self._table_state if st == 4)
        if n_dirty > 0:
            self._cleanliness = max(0.0, self._cleanliness - 0.016 * n_dirty)
        self._stock = min(1.0, self._stock + 0.015)

        # 9. Step reward
        reward += -0.1 + 0.05 * self._cleanliness

        done = self._t >= self.EPISODE_LEN
        info = {
            "served": int(served),
            "angry_left": int(angry_left),
            "burnout": bool(burnout),
            "t": int(self._t),
            "total_served": int(self._total_served),
            "total_angry": int(self._total_angry),
        }
        return self._get_state(), float(reward), bool(done), info

    def _spawn_customer(self) -> None:
        if len(self._queue) >= self.MAX_QUEUE:
            return
        max_p = float(self._rng.integers(16, 23))
        self._queue.append([max_p, max_p])

    def _seat_from_queue(self) -> None:
        for i in range(self.NUM_TABLES):
            if self._table_state[i] == 0 and self._queue:
                pat, max_p = self._queue.pop(0)
                self._table_state[i] = 1
                self._table_patience[i] = pat
                self._table_max_patience[i] = max_p
                self._table_cook[i] = 0
                self._table_eat[i] = 0

    def _get_state(self) -> np.ndarray:
        n_wo = sum(1 for st in self._table_state if st == 1)
        n_wf = sum(1 for st in self._table_state if st == 2)
        n_dirty = sum(1 for st in self._table_state if st == 4)
        n_free = sum(1 for st in self._table_state if st == 0)

        patiences: List[float] = [
            self._table_patience[i] / self._table_max_patience[i]
            for i in range(self.NUM_TABLES)
            if self._table_state[i] in (1, 2)
        ]
        patiences.extend(e[0] / e[1] for e in self._queue)
        min_p = min(patiences) if patiences else 1.0

        state = np.array(
            [
                self._stamina,
                self._cleanliness,
                self._stock,
                n_wo / self.NUM_TABLES,
                n_wf / self.NUM_TABLES,
                n_dirty / self.NUM_TABLES,
                min_p,
                len(self._queue) / self.MAX_QUEUE,
                n_free / self.NUM_TABLES,
            ],
            dtype=np.float32,
        )
        return np.clip(state, 0.0, 1.0).astype(np.float32)

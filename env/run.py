"""Multi-day endless run wrapper around RestaurantEnv (Section I)."""

from __future__ import annotations

from typing import Dict, Generator, List, Optional, Tuple

import numpy as np

from env.constants import (
    DIFF_RUSH_START_DAY,
    END_MESSAGES,
    END_REASON_QUIT_PLAYER,
    END_REASON_TIME_UP,
)
from env.restaurant_env import RestaurantEnv


class RestaurantRun:
    """Manages consecutive days (Day 1 -> Day 2 -> ...) until failure or player quit."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self._seed: Optional[int] = seed
        self.env: RestaurantEnv = RestaurantEnv(seed=seed)
        self.day: int = 1
        self.run_active: bool = True
        self.end_reason: Optional[str] = None
        self.end_message: str = ""
        self.day_history: List[Dict] = []
        self._recorded_days: set[int] = set()
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self._seed = seed
        state = self.env.reset(seed=self._seed)
        self.day = 1
        self.env.set_difficulty(0)
        self.run_active = True
        self.end_reason = None
        self.end_message = ""
        self.day_history = []
        self._recorded_days = set()
        return state

    # ------------------------------------------------------------------
    # Aggregated run totals
    # ------------------------------------------------------------------
    @property
    def run_earned(self) -> int:
        past = sum(d["earned"] for d in self.day_history)
        if self.day not in self._recorded_days:
            past += int(self.env.get_ledger()["earned"])
        return int(past)

    @property
    def run_lost(self) -> int:
        past = sum(d["lost"] for d in self.day_history)
        if self.day not in self._recorded_days:
            past += int(self.env.get_ledger()["lost"])
        return int(past)

    @property
    def run_net(self) -> int:
        return int(self.run_earned - self.run_lost)

    @property
    def run_star_rating(self) -> float:
        ratings = [d["star_rating"] for d in self.day_history]
        if self.day not in self._recorded_days:
            ratings.append(float(self.env.star_rating))
        return float(np.mean(ratings)) if ratings else 5.0

    @property
    def days_completed(self) -> int:
        return sum(1 for d in self.day_history if d["end_reason"] == END_REASON_TIME_UP)

    @property
    def days_survived(self) -> int:
        """Number of days reached/survived (at least 1 if Day 1 ran)."""
        if self.day_history:
            return len(self.day_history)
        return self.day

    @property
    def run_totals(self) -> Dict:
        best_day = max(self.day_history, key=lambda d: d["net"]) if self.day_history else None
        total_served = sum(d["served"] for d in self.day_history)
        total_angry = sum(d["angry_left"] for d in self.day_history)
        total_burnouts = sum(d["burnouts"] for d in self.day_history)
        if self.day not in self._recorded_days:
            total_served += int(self.env.total_served)
            total_angry += int(self.env.total_angry)
            total_burnouts += int(self.env.total_burnouts)
        return {
            "days_completed": int(self.days_completed),
            "days_survived": int(self.days_survived),
            "earned": int(self.run_earned),
            "lost": int(self.run_lost),
            "net": int(self.run_net),
            "served": int(total_served),
            "angry_left": int(total_angry),
            "burnouts": int(total_burnouts),
            "star_rating": float(self.run_star_rating),
            "best_day": best_day,
        }

    def get_aggregated_ledger(self) -> Dict:
        """Combine itemized ledger entries across all days of this run."""
        agg: Dict[str, List[int]] = {}
        sources = [d["ledger"] for d in self.day_history]
        if self.day not in self._recorded_days:
            sources.append(self.env.get_ledger())
        for ldg in sources:
            for item in ldg["items"]:
                lbl = item["label"]
                if lbl not in agg:
                    agg[lbl] = [0, 0]
                agg[lbl][0] += int(item["count"])
                agg[lbl][1] += int(item["coins"])
        items = []
        earned = 0
        lost = 0
        for lbl, (cnt, coins) in agg.items():
            items.append({"label": lbl, "count": cnt, "coins": coins})
            if coins >= 0:
                earned += coins
            else:
                lost += -coins
        return {"items": items, "earned": earned, "lost": lost, "net": earned - lost}

    def get_day_start_toast(self) -> str:
        if self.day <= 1:
            return "Day 1: Welcome! Serve guests & watch stamina"
        if self.day >= DIFF_RUSH_START_DAY:
            return f"Day {self.day}: more customers today — rush hour expected!"
        return f"Day {self.day}: more customers today"

    # ------------------------------------------------------------------
    # Day transitions & step delegation
    # ------------------------------------------------------------------
    def record_current_day(self, end_reason_override: Optional[str] = None) -> Dict:
        """Snapshot the current day into day_history (idempotent per day)."""
        if self.day in self._recorded_days:
            return self.day_history[-1]

        reason = end_reason_override or self.env.end_reason or END_REASON_TIME_UP
        ledger = self.env.get_ledger()
        entry = {
            "day": int(self.day),
            "end_reason": str(reason),
            "end_message": END_MESSAGES.get(str(reason), self.env.end_message),
            "earned": int(ledger["earned"]),
            "lost": int(ledger["lost"]),
            "net": int(ledger["net"]),
            "served": int(self.env.total_served),
            "angry_left": int(self.env.total_angry),
            "burnouts": int(self.env.total_burnouts),
            "game_time": float(self.env.game_time),
            "star_rating": float(self.env.star_rating),
            "ledger": ledger,
        }
        self.day_history.append(entry)
        self._recorded_days.add(self.day)
        return entry

    def start_next_day(self) -> np.ndarray:
        """Advance to Day N+1 with overnight reset and ramped difficulty."""
        if self.day not in self._recorded_days:
            self.record_current_day()
        self.day += 1
        self.run_active = True
        self.end_reason = None
        self.end_message = ""
        return self.env.start_next_day_state(day=self.day, carry_stamina=self.env.stamina)

    def quit_run(self, reason: str = END_REASON_QUIT_PLAYER) -> Dict:
        """End the run early (player quit or agent clock-out) and record partial day."""
        entry = self.record_current_day(end_reason_override=reason)
        self.run_active = False
        self.end_reason = reason
        self.end_message = END_MESSAGES.get(reason, "Run ended.")
        return entry

    def _enrich_info(self, info: Dict, day_done: bool) -> Dict:
        if day_done:
            reason = info.get("end_reason") or self.env.end_reason or END_REASON_TIME_UP
            self.record_current_day(end_reason_override=reason)
            if reason != END_REASON_TIME_UP:
                self.run_active = False
                self.end_reason = reason
                self.end_message = END_MESSAGES.get(reason, info.get("end_message", ""))
        out = dict(info)
        out["day"] = int(self.day)
        out["run_net"] = int(self.run_net)
        out["run_active"] = bool(self.run_active)
        return out

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Step the current day's RestaurantEnv and update run totals when day ends."""
        state, reward, done, info = self.env.step(action)
        info = self._enrich_info(info, done)
        return state, reward, done, info

    def step_iter(
        self,
        action: int,
    ) -> Generator[Tuple[np.ndarray, float, bool, Dict], None, None]:
        """Yield tick-by-tick updates for the current day and update run state when day ends."""
        for state, reward, done, info in self.env.step_iter(action):
            info = self._enrich_info(info, done)
            yield state, reward, done, info

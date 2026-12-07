"""Gameplay session recorder, CSV stats logger, and high-score manager."""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from utils.paths import user_data_dir

HUMAN_DATA_DIR = user_data_dir() / "human_data"
STATS_CSV_PATH = HUMAN_DATA_DIR / "stats.csv"
RUNS_CSV_PATH = HUMAN_DATA_DIR / "runs.csv"
HIGHSCORE_PATH = user_data_dir() / "highscore.json"

STATS_HEADER = [
    "timestamp",
    "run_id",
    "day",
    "player",
    "end_reason",
    "net",
    "earned",
    "lost",
    "served",
    "angry_left",
    "game_time",
]

RUNS_HEADER = [
    "timestamp",
    "run_id",
    "player",
    "end_reason",
    "days_survived",
    "run_net",
    "earned",
    "lost",
]


class SessionRecorder:
    """Records transitions during a day and saves session_<timestamp>.npz."""

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir: Path = Path(output_dir) if output_dir is not None else HUMAN_DATA_DIR
        self.reset()

    def reset(self) -> None:
        self._states: List[np.ndarray] = []
        self._actions: List[int] = []
        self._rewards: List[float] = []
        self._next_states: List[np.ndarray] = []
        self._dones: List[bool] = []
        self._sources: List[str] = []
        self._served: List[int] = []
        self._angry_left: List[int] = []
        self._burnouts: List[bool] = []
        self._t: List[int] = []

    def record_step(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        info: Dict,
        source: str,
    ) -> None:
        """Append one transition with source in {'human', 'idle', 'agent'}."""
        self._states.append(np.asarray(state, dtype=np.float32).copy())
        self._actions.append(int(action))
        self._rewards.append(float(reward))
        self._next_states.append(np.asarray(next_state, dtype=np.float32).copy())
        self._dones.append(bool(done))
        self._sources.append(str(source))
        self._served.append(int(info.get("served", 0)))
        self._angry_left.append(int(info.get("angry_left", 0)))
        self._burnouts.append(bool(info.get("burnout", False)))
        self._t.append(int(info.get("t", len(self._t) + 1)))

    @property
    def human_step_count(self) -> int:
        return sum(1 for src in self._sources if src == "human")

    @property
    def total_step_count(self) -> int:
        return len(self._actions)

    def save_session(
        self,
        day_num: int = 1,
        mode: str = "play",
        force: bool = False,
        write_stats: bool = True,
    ) -> Tuple[Optional[Path], int]:
        """Save session_<timestamp>.npz (including day number).

        Returns (saved_path_or_None, n_human_steps).
        Only saves if at least 1 'human' step was recorded (unless force=True).
        """
        n_human = self.human_step_count
        if self.total_step_count == 0 or (n_human == 0 and not force):
            return None, 0

        self.output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out_path = self.output_dir / f"session_{ts}.npz"

        total_reward = float(np.sum(self._rewards))
        total_served = int(np.sum(self._served))
        total_angry = int(np.sum(self._angry_left))

        np.savez_compressed(
            out_path,
            states=np.asarray(self._states, dtype=np.float32),
            actions=np.asarray(self._actions, dtype=np.int64),
            rewards=np.asarray(self._rewards, dtype=np.float32),
            next_states=np.asarray(self._next_states, dtype=np.float32),
            dones=np.asarray(self._dones, dtype=np.bool_),
            sources=np.asarray(self._sources, dtype="<U16"),
            served=np.asarray(self._served, dtype=np.int32),
            angry_left=np.asarray(self._angry_left, dtype=np.int32),
            burnouts=np.asarray(self._burnouts, dtype=np.bool_),
            t=np.asarray(self._t, dtype=np.int32),
            total_reward=np.float32(total_reward),
            human_steps=np.int32(n_human),
            day=np.int32(day_num),
        )

        if write_stats:
            save_day_stats_csv(
                run_id=ts,
                day=day_num,
                player="human" if mode in ("play", "manual") else mode,
                end_reason="SESSION",
                ledger={"net": int(round(total_reward)), "earned": max(0, int(round(total_reward))), "lost": 0},
                served=total_served,
                angry_left=total_angry,
                game_time=0.0,
                stats_path=self.output_dir / "stats.csv",
            )

        return out_path, n_human


def _ensure_csv_header(csv_path: Path, header: List[str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        first_line = csv_path.read_text(encoding="utf-8").splitlines()[:1]
        if first_line and first_line[0].split(",") == header:
            return
        # If an older schema exists, overwrite header cleanly only if file is empty or rewrite not destructive;
        # preserve existing lines? Better: if header differs, rotate old file once so schema stays clean.
        if first_line:
            backup = csv_path.with_suffix(".legacy.csv")
            if not backup.exists():
                csv_path.replace(backup)
            else:
                csv_path.unlink()
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(header)


def save_day_stats_csv(
    run_id: str,
    day: int,
    player: str,
    end_reason: str,
    ledger: Dict,
    served: int,
    angry_left: int,
    game_time: float,
    stats_path: Optional[Path] = None,
) -> None:
    """Append one per-day row to ml/human_data/stats.csv."""
    target = Path(stats_path) if stats_path is not None else STATS_CSV_PATH
    _ensure_csv_header(target, STATS_HEADER)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with target.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            [
                ts,
                run_id,
                int(day),
                player,
                end_reason,
                int(ledger.get("net", 0)),
                int(ledger.get("earned", 0)),
                int(ledger.get("lost", 0)),
                int(served),
                int(angry_left),
                f"{float(game_time):.1f}",
            ]
        )


def save_run_stats_csv(
    run_id: str,
    player: str,
    end_reason: str,
    days_survived: int,
    run_net: int,
    earned: int,
    lost: int,
    runs_path: Optional[Path] = None,
) -> None:
    """Append one run-level row to ml/human_data/runs.csv."""
    target = Path(runs_path) if runs_path is not None else RUNS_CSV_PATH
    _ensure_csv_header(target, RUNS_HEADER)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with target.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            [
                ts,
                run_id,
                player,
                end_reason,
                int(days_survived),
                int(run_net),
                int(earned),
                int(lost),
            ]
        )


def load_highscore(path: Optional[Path] = None) -> Dict:
    target = Path(path) if path is not None else HIGHSCORE_PATH
    try:
        if target.exists():
            data = json.loads(target.read_text(encoding="utf-8"))
            return {
                "best_days_survived": int(data.get("best_days_survived", 0)),
                "best_run_net": int(data.get("best_run_net", -999999)),
            }
    except Exception:
        pass
    return {"best_days_survived": 0, "best_run_net": -999999}


def update_highscore(
    days_survived: int,
    run_net: int,
    path: Optional[Path] = None,
) -> Tuple[bool, Dict]:
    """Update ui/highscore.json and return (is_new_record, highscore_dict)."""
    target = Path(path) if path is not None else HIGHSCORE_PATH
    cur = load_highscore(target)
    is_new_record = (days_survived > cur["best_days_survived"]) or (
        run_net > cur["best_run_net"]
    )
    updated = {
        "best_days_survived": max(cur["best_days_survived"], int(days_survived)),
        "best_run_net": max(cur["best_run_net"], int(run_net)),
    }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    except Exception:
        pass
    return is_new_record, updated

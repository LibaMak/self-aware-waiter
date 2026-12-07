"""SelfAwareAgent combining DQN policy with ensemble self-model risk awareness."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from ml.config import (
    ACTION_CALL_HELPER,
    ACTION_CLEAN,
    ACTION_NAMES,
    ACTION_REST,
    ACTION_SERVE,
    ACTION_TAKE_ORDER,
    CHECKPOINT_DIR,
    CONF_CAUTIOUS,
    CONF_NORMAL,
    DQN_CHECKPOINT,
    STD_SHIFT_THRESHOLD,
)
from ml.dqn import QNetwork, load_dqn, select_dqn_action
from ml.selfmodel import SelfModelEnsemble


class SelfAwareAgent:
    """Self-aware waiter agent matching the shared UI/ML contract.

    API:
      load(path=None)
      reset()
      act(state) -> int
      confidence(state, action) -> (mean, std)
      mode(state) -> "Normal" | "Cautious" | "Overloaded"
      explain(state) -> str
    """

    def __init__(self) -> None:
        self._dqn: Optional[QNetwork] = None
        self._ensemble: SelfModelEnsemble = SelfModelEnsemble()
        self._loaded: bool = False
        self._helper_cd: int = 0
        self._last_mode: str = "Normal"
        self._last_action: int = ACTION_TAKE_ORDER

    def load(self, path: Optional[str] = None) -> None:
        """Load DQN and 3-MLP self-model checkpoints from default or given directory."""
        if path is None:
            ckpt_dir = CHECKPOINT_DIR
            dqn_path = DQN_CHECKPOINT
        else:
            p = Path(path)
            if p.is_file():
                dqn_path = p
                ckpt_dir = p.parent
            else:
                ckpt_dir = p
                dqn_path = ckpt_dir / "dqn.pt"

        self._dqn = load_dqn(dqn_path)
        self._ensemble.load(ckpt_dir)
        self._loaded = True

    def save(self, path: Optional[str] = None) -> Path:
        """Save current DQN and 3-MLP self-model checkpoints to directory."""
        self._ensure_loaded()
        assert self._dqn is not None
        out_dir = Path(path) if path is not None else CHECKPOINT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self._dqn.state_dict(), out_dir / "dqn.pt")
        for idx, model in enumerate(self._ensemble.models):
            torch.save(model.state_dict(), out_dir / f"selfmodel_{idx}.pt")
        return out_dir

    def backup_checkpoints(self, backup_root: Optional[str] = None) -> Path:
        """Backup current checkpoints before overwriting."""
        from ml.learn_from_human import backup_checkpoints as _backup

        return _backup(
            checkpoint_dir=CHECKPOINT_DIR,
            backup_root=Path(backup_root) if backup_root is not None else None,
        )

    def rollback_checkpoints(self, backup_dir: Path | str) -> None:
        """Restore checkpoints from backup_dir and reload into this agent."""
        from ml.learn_from_human import rollback_checkpoints as _rollback

        _rollback(Path(backup_dir), checkpoint_dir=CHECKPOINT_DIR)
        self.load(None)

    def finetune_from_human(
        self,
        paths: Optional[Sequence[Path | str]] = None,
        epochs: int = 10,
        rounds: int = 1,
        eval_episodes: int = 100,
        checkpoint_dir: Optional[Path | str] = None,
        base_data_path: Optional[Path | str] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        write_artifacts: bool = True,
    ) -> Dict[str, Any]:
        """Offline fine-tuning from recorded human gameplay with safety rollback."""
        from ml.learn_from_human import learn_from_human

        result = learn_from_human(
            paths=paths,
            epochs=epochs,
            rounds=rounds,
            eval_episodes=eval_episodes,
            checkpoint_dir=Path(checkpoint_dir) if checkpoint_dir is not None else None,
            base_data_path=Path(base_data_path) if base_data_path is not None else None,
            progress_callback=progress_callback,
            write_artifacts=write_artifacts,
        )
        # Reload latest (kept or rolled-back) weights
        self.load(str(checkpoint_dir) if checkpoint_dir is not None else None)
        return result

    def reset(self) -> None:
        """Reset per-episode internal tracking."""
        self._helper_cd = 0
        self._last_mode = "Normal"
        self._last_action = ACTION_TAKE_ORDER

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load(None)

    def _dqn_action(self, state: np.ndarray) -> int:
        self._ensure_loaded()
        assert self._dqn is not None
        return select_dqn_action(self._dqn, state)

    def confidence(self, state: np.ndarray, action: int) -> Tuple[float, float]:
        """Return (mean, std) predicted success probability for (state, action)."""
        self._ensure_loaded()
        return self._ensemble.confidence(state, int(action))

    def mode(self, state: np.ndarray) -> str:
        """Return 'Normal', 'Cautious', or 'Overloaded' based on DQN action confidence."""
        dqn_act = self._dqn_action(state)
        mean, std = self.confidence(state, dqn_act)

        if mean >= CONF_NORMAL:
            level = 0  # Normal
        elif mean >= CONF_CAUTIOUS:
            level = 1  # Cautious
        else:
            level = 2  # Overloaded

        # High ensemble uncertainty shifts one level more cautious
        if std > STD_SHIFT_THRESHOLD:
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
            # Follow DQN; guard only against imminent burnout on physical work actions
            if stamina <= 0.18 and dqn_act in (ACTION_TAKE_ORDER, ACTION_SERVE, ACTION_CLEAN):
                chosen = ACTION_REST
            else:
                chosen = dqn_act

        elif op_mode == "Cautious":
            # Cautious: prevent collapse first, call helper during rush, prioritize urgent customers before long cleans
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
            # Overloaded: stop collapse first, call helper on rush, rescue urgent customers, prevent dirty shutdown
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
                self._helper_cd = 5  # ~20 game seconds in physical macro-steps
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

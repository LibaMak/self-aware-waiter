"""Collect (state, action, label) transitions for training the self-model ensemble."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ml.config import (
    COLLECT_EPISODES,
    COLLECT_EPS_RANGE,
    COLLECT_HORIZON,
    COLLECT_STRESS_PROB,
    DATA_PATH,
    DQN_CHECKPOINT,
    GLOBAL_SEED,
    N_ACTIONS,
    make_env,
)
from ml.dqn import load_dqn, select_dqn_action


def collect_dataset(
    n_episodes: int = COLLECT_EPISODES,
    horizon: int = COLLECT_HORIZON,
    seed: int = GLOBAL_SEED + 500,
    dqn_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, float]:
    """Run DQN + epsilon-random + stress events and save ml/data.npz.

    Label = 1 if in the next `horizon` steps there is NO angry_left and NO burnout, else 0.
    """
    model = load_dqn(dqn_path or DQN_CHECKPOINT)
    out_path = Path(output_path) if output_path is not None else DATA_PATH
    rng = np.random.default_rng(seed)

    all_states: List[np.ndarray] = []
    all_actions: List[int] = []
    all_labels: List[int] = []

    for ep in range(n_episodes):
        ep_seed = seed + ep * 17
        env = make_env(seed=ep_seed)
        state = env.reset(seed=ep_seed)
        if hasattr(env, "set_difficulty"):
            env.set_difficulty(int(rng.choice((0, 3, 6, 9, 12))))

        eps = float(rng.uniform(COLLECT_EPS_RANGE[0], COLLECT_EPS_RANGE[1]))

        # Schedule 1-2 random stress events on a fraction of episodes
        stress_steps = set()
        if rng.random() < COLLECT_STRESS_PROB:
            n_events = int(rng.integers(1, 3))
            for _ in range(n_events):
                stress_steps.add(int(rng.integers(5, 45)))

        ep_states: List[np.ndarray] = []
        ep_actions: List[int] = []
        ep_failures: List[bool] = []

        done = False
        step_idx = 0
        while not done:
            if step_idx in stress_steps:
                event_type = int(rng.integers(0, 4))
                if event_type == 0:
                    env.set_stamina(float(rng.uniform(0.08, 0.28)))
                elif event_type == 1:
                    env.trigger_rush(int(rng.integers(30, 55)))
                elif event_type == 2:
                    env.set_stock(float(rng.uniform(0.05, 0.18)))
                else:
                    # Combined stress: low stamina + rush
                    env.set_stamina(float(rng.uniform(0.12, 0.25)))
                    env.trigger_rush(int(rng.integers(35, 50)))
                # Refresh state after stress injection if helper exists, else step will reflect it
                if hasattr(env, "_get_state"):
                    state = env._get_state()

            if rng.random() < eps:
                action = int(rng.integers(0, N_ACTIONS))
            else:
                action = select_dqn_action(model, state)

            next_state, _, done, info = env.step(action)
            failed = (info.get("angry_left", 0) > 0) or bool(info.get("burnout", False))

            ep_states.append(state.copy())
            ep_actions.append(action)
            ep_failures.append(failed)

            state = next_state
            step_idx += 1

        # Compute forward-looking labels over the next `horizon` steps
        n_steps = len(ep_states)
        fail_arr = np.array(ep_failures, dtype=np.int32)
        # Prefix sum for O(1) window failure check
        prefix = np.zeros(n_steps + 1, dtype=np.int32)
        prefix[1:] = np.cumsum(fail_arr)

        for t in range(n_steps - horizon + 1):
            window_fails = int(prefix[t + horizon] - prefix[t])
            label = 1 if window_fails == 0 else 0
            all_states.append(ep_states[t])
            all_actions.append(ep_actions[t])
            all_labels.append(label)

    states_np = np.asarray(all_states, dtype=np.float32)
    actions_np = np.asarray(all_actions, dtype=np.int64)
    labels_np = np.asarray(all_labels, dtype=np.float32)

    raw_pos_rate = float(np.mean(labels_np))
    print(
        f"[Collect] Raw samples: {len(labels_np)} | "
        f"pos (safe)={raw_pos_rate:.3f}, neg (fail)={1.0 - raw_pos_rate:.3f}"
    )

    # Sensible balancing: cap majority class at 1.5x minority class if heavily skewed
    pos_idx = np.where(labels_np == 1.0)[0]
    neg_idx = np.where(labels_np == 0.0)[0]
    if len(pos_idx) > 0 and len(neg_idx) > 0:
        max_ratio = 1.5
        if len(pos_idx) > int(len(neg_idx) * max_ratio):
            pos_keep = rng.choice(pos_idx, size=int(len(neg_idx) * max_ratio), replace=False)
            keep_idx = np.concatenate([pos_keep, neg_idx])
        elif len(neg_idx) > int(len(pos_idx) * max_ratio):
            neg_keep = rng.choice(neg_idx, size=int(len(pos_idx) * max_ratio), replace=False)
            keep_idx = np.concatenate([pos_idx, neg_keep])
        else:
            keep_idx = np.arange(len(labels_np))
        rng.shuffle(keep_idx)
        states_np = states_np[keep_idx]
        actions_np = actions_np[keep_idx]
        labels_np = labels_np[keep_idx]

    bal_pos_rate = float(np.mean(labels_np))
    print(
        f"[Collect] Saved samples: {len(labels_np)} -> {out_path} | "
        f"pos={bal_pos_rate:.3f}, neg={1.0 - bal_pos_rate:.3f}"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, states=states_np, actions=actions_np, labels=labels_np)

    return {
        "n_samples": float(len(labels_np)),
        "raw_pos_rate": raw_pos_rate,
        "balanced_pos_rate": bal_pos_rate,
    }


if __name__ == "__main__":
    collect_dataset()

"""Offline human-in-the-loop fine-tuning with safety evaluation and automatic rollback.

Usage:
  python -m ml.learn_from_human --rounds 1
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import shutil
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.config import (
    CHECKPOINT_DIR,
    COLLECT_HORIZON,
    DATA_PATH,
    DQN_CHECKPOINT,
    DQN_GAMMA,
    DQN_GRAD_CLIP,
    DQN_REWARD_SCALE,
    ENSEMBLE_SEEDS,
    EVAL_BASE_SEED,
    EVAL_EPISODES,
    GLOBAL_SEED,
    ML_DIR,
    N_ACTIONS,
    N_STATE,
    PLOTS_DIR,
    SELFMODEL_BATCH_SIZE,
    SELFMODEL_PATIENCE,
    SELFMODEL_VAL_SPLIT,
    ensure_dirs,
    make_env,
)
from ml.dqn import QNetwork, ReplayBuffer, load_dqn, select_dqn_action
from ml.evaluate import _run_eval_episodes
from ml.selfmodel import SelfModelEnsemble, SelfModelMLP, encode_state_action
from utils.paths import user_data_dir

HUMAN_DATA_DIR: Path = user_data_dir() / "human_data"
LEGACY_HUMAN_DATA_DIR: Path = ML_DIR / "human_data"
HUMAN_RESULTS_MD: Path = ML_DIR / "results_human_learning.md"
HUMAN_PLOT_PATH: Path = PLOTS_DIR / "human_learning.png"

ProgressFn = Optional[Callable[[float, str], None]]


def _emit(cb: ProgressFn, frac: float, msg: str) -> None:
    if cb is not None:
        cb(float(np.clip(frac, 0.0, 1.0)), msg)


def backup_checkpoints(
    checkpoint_dir: Optional[Path] = None,
    backup_root: Optional[Path] = None,
) -> Path:
    """Copy current dqn.pt and selfmodel_*.pt to backup_<timestamp>/."""
    src_dir = Path(checkpoint_dir) if checkpoint_dir is not None else CHECKPOINT_DIR
    dst_root = Path(backup_root) if backup_root is not None else src_dir
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    backup_dir = dst_root / f"backup_{ts}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    for fname in ["dqn.pt"] + [f"selfmodel_{i}.pt" for i in range(len(ENSEMBLE_SEEDS))]:
        src = src_dir / fname
        if src.exists():
            shutil.copy2(src, backup_dir / fname)
    return backup_dir


def rollback_checkpoints(
    backup_dir: Path,
    checkpoint_dir: Optional[Path] = None,
) -> None:
    """Restore checkpoints from backup_dir back into checkpoint_dir."""
    dst_dir = Path(checkpoint_dir) if checkpoint_dir is not None else CHECKPOINT_DIR
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["dqn.pt"] + [f"selfmodel_{i}.pt" for i in range(len(ENSEMBLE_SEEDS))]:
        src = Path(backup_dir) / fname
        if src.exists():
            shutil.copy2(src, dst_dir / fname)


def compute_random_median_reward(n_episodes: int = 20, seed: int = 4000) -> float:
    """Median episode reward of a random policy (threshold for decent human days)."""
    rewards: List[float] = []
    for ep in range(n_episodes):
        ep_seed = seed + ep
        env = make_env(seed=ep_seed)
        env.reset(seed=ep_seed)
        rng = np.random.default_rng(ep_seed + 555)
        tot = 0.0
        done = False
        while not done:
            _, r, done, _ = env.step(int(rng.integers(0, N_ACTIONS)))
            tot += r
        rewards.append(tot)
    return float(np.median(rewards))


def discover_human_sessions(paths: Optional[Sequence[Path | str]] = None) -> List[Path]:
    if paths is not None:
        return [Path(p) for p in paths if Path(p).exists()]
    found: List[Path] = []
    for folder in (HUMAN_DATA_DIR, LEGACY_HUMAN_DATA_DIR):
        if folder.exists():
            found.extend(sorted(folder.glob("session_*.npz")))
    return found


def load_human_sessions(
    paths: Sequence[Path],
    min_bc_reward: float,
    horizon: int = COLLECT_HORIZON,
) -> Dict[str, Any]:
    """Load human sessions, filtering decent days for BC and excluding idle steps."""
    bc_states: List[np.ndarray] = []
    bc_actions: List[int] = []
    bc_rewards: List[float] = []
    bc_next_states: List[np.ndarray] = []
    bc_dones: List[bool] = []
    bc_weights: List[float] = []

    sm_states: List[np.ndarray] = []
    sm_actions: List[int] = []
    sm_labels: List[float] = []

    n_sessions_total = 0
    n_sessions_decent = 0
    n_idle_excluded = 0

    for p in paths:
        data = np.load(p, allow_pickle=False)
        states = data["states"].astype(np.float32)
        actions = data["actions"].astype(np.int64)
        rewards = data["rewards"].astype(np.float32)
        next_states = data["next_states"].astype(np.float32)
        dones = data["dones"].astype(np.bool_)
        sources = data["sources"].astype(str)
        angry_left = data["angry_left"].astype(np.int32)
        burnouts = data["burnouts"].astype(np.bool_)
        total_reward = float(data["total_reward"]) if "total_reward" in data else float(np.sum(rewards))

        n = len(actions)
        if n == 0:
            continue
        n_sessions_total += 1
        decent = total_reward >= min_bc_reward
        if decent:
            n_sessions_decent += 1

        # Compute 20-step failure labels on the full episode trajectory
        fail_arr = ((angry_left > 0) | burnouts).astype(np.int32)
        prefix = np.zeros(n + 1, dtype=np.int32)
        prefix[1:] = np.cumsum(fail_arr)

        for i in range(n):
            src = str(sources[i])
            if src == "idle":
                n_idle_excluded += 1
                continue

            # Self-model uses ALL non-idle data where horizon fits (or remaining tail for short sessions)
            end_idx = min(n, i + horizon)
            if end_idx - i >= min(horizon, n):
                label = 1.0 if int(prefix[end_idx] - prefix[i]) == 0 else 0.0
                sm_states.append(states[i])
                sm_actions.append(int(actions[i]))
                sm_labels.append(label)

            # Behavior cloning & DQN human replay use only decent human days & source == "human"
            if decent and src == "human":
                bc_states.append(states[i])
                bc_actions.append(int(actions[i]))
                bc_rewards.append(float(rewards[i]))
                bc_next_states.append(next_states[i])
                bc_dones.append(bool(dones[i]))
                # Prioritize positive-reward transitions slightly
                bc_weights.append(2.0 if rewards[i] > 0.0 else 1.0)

    return {
        "n_sessions_total": n_sessions_total,
        "n_sessions_decent": n_sessions_decent,
        "n_idle_excluded": n_idle_excluded,
        "bc_states": np.asarray(bc_states, dtype=np.float32) if bc_states else np.zeros((0, N_STATE), dtype=np.float32),
        "bc_actions": np.asarray(bc_actions, dtype=np.int64) if bc_actions else np.zeros((0,), dtype=np.int64),
        "bc_rewards": np.asarray(bc_rewards, dtype=np.float32) if bc_rewards else np.zeros((0,), dtype=np.float32),
        "bc_next_states": np.asarray(bc_next_states, dtype=np.float32) if bc_next_states else np.zeros((0, N_STATE), dtype=np.float32),
        "bc_dones": np.asarray(bc_dones, dtype=np.float32) if bc_dones else np.zeros((0,), dtype=np.float32),
        "bc_weights": np.asarray(bc_weights, dtype=np.float64) if bc_weights else np.zeros((0,), dtype=np.float64),
        "sm_states": np.asarray(sm_states, dtype=np.float32) if sm_states else np.zeros((0, N_STATE), dtype=np.float32),
        "sm_actions": np.asarray(sm_actions, dtype=np.int64) if sm_actions else np.zeros((0,), dtype=np.int64),
        "sm_labels": np.asarray(sm_labels, dtype=np.float32) if sm_labels else np.zeros((0,), dtype=np.float32),
    }


def _collect_agent_replay(
    model: QNetwork,
    n_episodes: int = 25,
    seed: int = 6100,
) -> ReplayBuffer:
    buf = ReplayBuffer(capacity=max(10_000, n_episodes * 320), state_dim=N_STATE)
    rng = np.random.default_rng(seed)
    for ep in range(n_episodes):
        env = make_env(seed=seed + ep)
        state = env.reset(seed=seed + ep)
        done = False
        while not done:
            action = int(rng.integers(0, N_ACTIONS)) if rng.random() < 0.08 else select_dqn_action(model, state)
            next_state, r, done, _ = env.step(action)
            buf.push(state, action, r * DQN_REWARD_SCALE, next_state, done)
            state = next_state
    return buf


def _finetune_dqn(
    policy_net: QNetwork,
    human_data: Dict[str, Any],
    epochs: int = 12,
    lr: float = 2e-4,
    bc_weight_start: float = 0.20,
    seed: int = GLOBAL_SEED,
    agent_episodes: int = 25,
) -> QNetwork:
    """Fine-tune DQN with 70% agent + 30% prioritized human transitions + decaying BC loss."""
    n_human = len(human_data["bc_actions"])
    if n_human == 0:
        return policy_net

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    agent_buf = _collect_agent_replay(policy_net, n_episodes=agent_episodes, seed=seed + 300)
    target_net = QNetwork()
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=lr)
    huber = nn.SmoothL1Loss()
    ce_loss = nn.CrossEntropyLoss()

    probs = human_data["bc_weights"] / np.sum(human_data["bc_weights"])
    batch_total = 128
    batch_human = max(8, int(round(batch_total * 0.30)))
    batch_agent = batch_total - batch_human
    steps_per_epoch = max(10, min(60, n_human // 8 + 10))
    total_steps = epochs * steps_per_epoch

    policy_net.train()
    step_idx = 0
    for _ in range(epochs):
        for _ in range(steps_per_epoch):
            step_idx += 1
            # 70% agent transitions
            sa, aa, ra, nsa, da = agent_buf.sample(batch_agent, rng)

            # 30% prioritized human transitions
            h_idx = rng.choice(n_human, size=batch_human, replace=True, p=probs)
            sh = torch.from_numpy(human_data["bc_states"][h_idx])
            ah = torch.from_numpy(human_data["bc_actions"][h_idx])
            rh = torch.from_numpy(human_data["bc_rewards"][h_idx] * DQN_REWARD_SCALE)
            nsh = torch.from_numpy(human_data["bc_next_states"][h_idx])
            dh = torch.from_numpy(human_data["bc_dones"][h_idx])

            s_b = torch.cat([sa, sh], dim=0)
            a_b = torch.cat([aa, ah], dim=0)
            r_b = torch.cat([ra, rh], dim=0)
            ns_b = torch.cat([nsa, nsh], dim=0)
            d_b = torch.cat([da, dh], dim=0)

            q_all = policy_net(s_b)
            q_pred = q_all.gather(1, a_b.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_a = policy_net(ns_b).argmax(dim=1, keepdim=True)
                next_q = target_net(ns_b).gather(1, next_a).squeeze(1)
                q_target = r_b + DQN_GAMMA * (1.0 - d_b) * next_q

            td_loss = huber(q_pred, q_target)

            # Decaying behavior-cloning loss on human actions
            decay = max(0.1, 1.0 - step_idx / max(1, total_steps))
            bc_w = bc_weight_start * decay
            q_human = policy_net(sh)
            bc_loss = ce_loss(q_human, ah)

            loss = td_loss + bc_w * bc_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy_net.parameters(), DQN_GRAD_CLIP)
            optimizer.step()

            if step_idx % 50 == 0:
                target_net.load_state_dict(policy_net.state_dict())

    policy_net.eval()
    return policy_net


def _finetune_selfmodel(
    ensemble: SelfModelEnsemble,
    human_data: Dict[str, Any],
    base_data_path: Optional[Path] = None,
    epochs: int = 12,
    lr: float = 5e-4,
) -> SelfModelEnsemble:
    """Append human 20-step labeled data and fine-tune all 3 ensemble MLPs."""
    if len(human_data["sm_labels"]) == 0:
        return ensemble

    X_h = encode_state_action(human_data["sm_states"], human_data["sm_actions"])
    y_h = human_data["sm_labels"].astype(np.float32)

    d_path = Path(base_data_path) if base_data_path is not None else DATA_PATH
    if d_path.exists():
        raw = np.load(d_path)
        X_base = encode_state_action(raw["states"], raw["actions"])
        y_base = raw["labels"].astype(np.float32)
        X = np.concatenate([X_base, X_h], axis=0)
        y = np.concatenate([y_base, y_h], axis=0)
    else:
        X, y = X_h, y_h

    if len(y) < 10:
        return ensemble

    split_rng = np.random.default_rng(GLOBAL_SEED + 7)
    perm = split_rng.permutation(len(y))
    n_val = max(2, int(len(y) * SELFMODEL_VAL_SPLIT))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    if len(train_idx) == 0:
        return ensemble

    X_train, y_train = X[train_idx], y[train_idx]
    X_val_t = torch.from_numpy(X[val_idx])
    y_val_t = torch.from_numpy(y[val_idx])
    criterion = nn.BCELoss()

    for idx, model in enumerate(ensemble.models):
        torch.manual_seed(ENSEMBLE_SEEDS[idx] + 500)
        ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        loader = DataLoader(ds, batch_size=min(SELFMODEL_BATCH_SIZE, len(X_train)), shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        best_val = float("inf")
        best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        wait = 0

        for _ in range(epochs):
            model.train()
            for bx, by in loader:
                pred = model(bx).clamp(1e-6, 1.0 - 1e-6)
                loss = criterion(pred, by)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                v_pred = model(X_val_t).clamp(1e-6, 1.0 - 1e-6)
                v_loss = float(criterion(v_pred, y_val_t).item())

            if v_loss < best_val - 1e-4:
                best_val = v_loss
                best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= SELFMODEL_PATIENCE:
                    break

        model.load_state_dict(best_weights)
        model.eval()

    return ensemble


def evaluate_agent_safety(
    agent: Any,
    n_episodes: int = EVAL_EPISODES,
    base_seed: int = EVAL_BASE_SEED + 3000,
) -> Dict[str, float]:
    """Evaluate agent across both normal and stress episodes for safety gate."""
    half = max(1, n_episodes // 2)
    normal = _run_eval_episodes(
        act_fn=agent.act,
        reset_fn=agent.reset,
        n_episodes=half,
        base_seed=base_seed,
        stress=False,
    )
    stress = _run_eval_episodes(
        act_fn=agent.act,
        reset_fn=agent.reset,
        n_episodes=n_episodes - half,
        base_seed=base_seed + 1000,
        stress=True,
    )
    return {
        "avg_reward": 0.5 * (normal["avg_reward"] + stress["avg_reward"]),
        "normal_reward": normal["avg_reward"],
        "stress_reward": stress["avg_reward"],
        "avg_served": 0.5 * (normal["avg_served"] + stress["avg_served"]),
        "avg_angry": 0.5 * (normal["avg_angry"] + stress["avg_angry"]),
        "avg_burnouts": 0.5 * (normal["avg_burnouts"] + stress["avg_burnouts"]),
    }


def check_safety_gate(
    old_metrics: Dict[str, float],
    new_metrics: Dict[str, float],
) -> Tuple[bool, str]:
    """Keep new checkpoints ONLY if reward >= 95% of old AND burnouts/angry not worse."""
    old_r = old_metrics["avg_reward"]
    new_r = new_metrics["avg_reward"]
    min_reward = old_r * 0.95 if old_r > 0 else old_r - 0.05 * abs(old_r)

    reasons: List[str] = []
    if new_r < min_reward:
        reasons.append(f"avg_reward dropped ({new_r:.2f} < 95% threshold {min_reward:.2f})")
    if new_metrics["avg_burnouts"] > old_metrics["avg_burnouts"] + 1e-6:
        reasons.append(
            f"burnouts worsened ({new_metrics['avg_burnouts']:.3f} > {old_metrics['avg_burnouts']:.3f})"
        )
    if new_metrics["avg_angry"] > old_metrics["avg_angry"] + 0.10:
        reasons.append(
            f"angry_leaves worsened ({new_metrics['avg_angry']:.2f} > {old_metrics['avg_angry']:.2f})"
        )

    if reasons:
        return False, "; ".join(reasons)
    return True, "Passed safety gate (reward >= 95%, burnouts & angry leaves not worse)."


def _append_human_results_md(
    round_idx: int,
    old_m: Dict[str, float],
    new_m: Dict[str, float],
    kept: bool,
    reason: str,
    n_sessions: int,
    n_bc_steps: int,
    out_md: Path = HUMAN_RESULTS_MD,
) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header_needed = not out_md.exists()
    with out_md.open("a", encoding="utf-8") as f:
        if header_needed:
            f.write("# Self-Aware Waiter — Human-in-the-Loop Learning Log\n\n")
        status = "KEPT" if kept else "ROLLED BACK"
        f.write(
            f"## Round {round_idx} ({ts}) — **{status}**\n\n"
            f"- Sessions loaded: {n_sessions} | Human BC steps: {n_bc_steps}\n"
            f"- Decision: {reason}\n\n"
            "| Stage | Avg Reward | Normal Reward | Stress Reward | Avg Served | Avg Angry | Avg Burnouts |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n"
            f"| Before | {old_m['avg_reward']:.2f} | {old_m['normal_reward']:.2f} | "
            f"{old_m['stress_reward']:.2f} | {old_m['avg_served']:.2f} | "
            f"{old_m['avg_angry']:.2f} | {old_m['avg_burnouts']:.3f} |\n"
            f"| After  | {new_m['avg_reward']:.2f} | {new_m['normal_reward']:.2f} | "
            f"{new_m['stress_reward']:.2f} | {new_m['avg_served']:.2f} | "
            f"{new_m['avg_angry']:.2f} | {new_m['avg_burnouts']:.3f} |\n\n"
        )


def _plot_human_learning(
    history: List[Dict[str, Any]],
    out_path: Path = HUMAN_PLOT_PATH,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rounds = [h["round"] for h in history]
    before = [h["old_metrics"]["avg_reward"] for h in history]
    after = [h["new_metrics"]["avg_reward"] for h in history]

    x = np.arange(len(rounds))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    b1 = ax.bar(x - width / 2, before, width, label="Before fine-tuning", color="#64748B")
    b2 = ax.bar(x + width / 2, after, width, label="After fine-tuning", color="#10B981")

    for bar, h in zip(b2, history):
        tag = "KEPT" if h["kept"] else "ROLLBACK"
        ax.annotate(
            f"{bar.get_height():.1f}\n({tag})",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for bar in b1:
        ax.annotate(
            f"{bar.get_height():.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_title("Human-in-the-Loop Fine-Tuning (Before vs After per Round)")
    ax.set_xlabel("Training Round")
    ax.set_ylabel("Combined Avg Reward (Normal + Stress)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Round {r}" for r in rounds])
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def learn_from_human(
    paths: Optional[Sequence[Path | str]] = None,
    epochs: int = 10,
    rounds: int = 1,
    eval_episodes: int = EVAL_EPISODES,
    checkpoint_dir: Optional[Path] = None,
    base_data_path: Optional[Path] = None,
    progress_callback: ProgressFn = None,
    write_artifacts: bool = True,
) -> Dict[str, Any]:
    """Run offline fine-tuning from recorded human sessions with safety rollback."""
    from ml.agent import SelfAwareAgent

    ensure_dirs()
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else CHECKPOINT_DIR
    session_paths = discover_human_sessions(paths)

    if not session_paths:
        msg = "No human session files found in ml/human_data/. Play a day first!"
        print(f"[HumanLearn] {msg}")
        _emit(progress_callback, 1.0, msg)
        return {"ok": False, "kept": False, "reason": msg, "rounds": []}

    _emit(progress_callback, 0.05, f"Found {len(session_paths)} session(s). Computing baseline...")
    rand_median = compute_random_median_reward(n_episodes=15)
    human_data = load_human_sessions(session_paths, min_bc_reward=rand_median)

    print(
        f"[HumanLearn] Sessions: {human_data['n_sessions_total']} "
        f"(decent >= {rand_median:.1f}: {human_data['n_sessions_decent']}) | "
        f"BC human steps: {len(human_data['bc_actions'])} | "
        f"SM steps: {len(human_data['sm_labels'])} | "
        f"Idle excluded: {human_data['n_idle_excluded']}"
    )

    if len(human_data["bc_actions"]) == 0 and len(human_data["sm_labels"]) == 0:
        msg = "No non-idle human steps available for training."
        print(f"[HumanLearn] {msg}")
        _emit(progress_callback, 1.0, msg)
        return {"ok": False, "kept": False, "reason": msg, "rounds": []}

    history: List[Dict[str, Any]] = []
    for r_idx in range(1, max(1, rounds) + 1):
        base_frac = (r_idx - 1) / max(1, rounds)
        span = 1.0 / max(1, rounds)

        _emit(progress_callback, base_frac + 0.10 * span, f"Round {r_idx}/{rounds}: Backing up checkpoints...")
        backup_dir = backup_checkpoints(ckpt_dir)

        old_agent = SelfAwareAgent()
        old_agent.load(str(ckpt_dir))

        _emit(progress_callback, base_frac + 0.25 * span, f"Round {r_idx}/{rounds}: Evaluating current agent...")
        old_metrics = evaluate_agent_safety(old_agent, n_episodes=eval_episodes)

        _emit(progress_callback, base_frac + 0.45 * span, f"Round {r_idx}/{rounds}: Fine-tuning DQN with human data...")
        dqn_model = load_dqn(ckpt_dir / "dqn.pt")
        dqn_model = _finetune_dqn(
            dqn_model,
            human_data=human_data,
            epochs=epochs,
            seed=GLOBAL_SEED + r_idx * 31,
            agent_episodes=max(8, min(25, eval_episodes)),
        )

        _emit(progress_callback, base_frac + 0.65 * span, f"Round {r_idx}/{rounds}: Fine-tuning self-model ensemble...")
        ensemble = SelfModelEnsemble()
        ensemble.load(ckpt_dir)
        ensemble = _finetune_selfmodel(
            ensemble,
            human_data=human_data,
            base_data_path=base_data_path,
            epochs=epochs,
        )

        # Save candidate checkpoints temporarily into ckpt_dir and evaluate
        torch.save(dqn_model.state_dict(), ckpt_dir / "dqn.pt")
        for i, m in enumerate(ensemble.models):
            torch.save(m.state_dict(), ckpt_dir / f"selfmodel_{i}.pt")

        new_agent = SelfAwareAgent()
        new_agent.load(str(ckpt_dir))

        _emit(progress_callback, base_frac + 0.85 * span, f"Round {r_idx}/{rounds}: Running safety evaluation...")
        new_metrics = evaluate_agent_safety(new_agent, n_episodes=eval_episodes)

        kept, reason = check_safety_gate(old_metrics, new_metrics)
        if not kept:
            rollback_checkpoints(backup_dir, ckpt_dir)
            print(f"[HumanLearn] Round {r_idx} ROLLED BACK: {reason}")
        else:
            print(f"[HumanLearn] Round {r_idx} KEPT: {reason}")

        print(
            f"  Before -> reward={old_metrics['avg_reward']:.2f} "
            f"(N={old_metrics['normal_reward']:.1f}, S={old_metrics['stress_reward']:.1f}) | "
            f"angry={old_metrics['avg_angry']:.2f} | burnouts={old_metrics['avg_burnouts']:.3f}"
        )
        print(
            f"  After  -> reward={new_metrics['avg_reward']:.2f} "
            f"(N={new_metrics['normal_reward']:.1f}, S={new_metrics['stress_reward']:.1f}) | "
            f"angry={new_metrics['avg_angry']:.2f} | burnouts={new_metrics['avg_burnouts']:.3f}"
        )

        round_info = {
            "round": r_idx,
            "kept": kept,
            "reason": reason,
            "backup_dir": str(backup_dir),
            "old_metrics": old_metrics,
            "new_metrics": new_metrics,
        }
        history.append(round_info)

        if write_artifacts:
            _append_human_results_md(
                round_idx=r_idx,
                old_m=old_metrics,
                new_m=new_metrics,
                kept=kept,
                reason=reason,
                n_sessions=human_data["n_sessions_total"],
                n_bc_steps=len(human_data["bc_actions"]),
            )

    if write_artifacts and history:
        _plot_human_learning(history)

    final_kept = any(h["kept"] for h in history)
    last = history[-1]
    summary_msg = (
        f"Done! {'Kept updated agent' if last['kept'] else 'Rolled back (kept safe agent)'}: "
        f"reward {last['old_metrics']['avg_reward']:.1f} -> {last['new_metrics']['avg_reward']:.1f}"
    )
    _emit(progress_callback, 1.0, summary_msg)

    return {
        "ok": True,
        "kept": final_kept,
        "reason": last["reason"],
        "rounds": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune SelfAwareAgent from recorded human gameplay.")
    parser.add_argument("--rounds", type=int, default=1, help="Number of fine-tuning rounds (default: 1).")
    parser.add_argument("--epochs", type=int, default=10, help="Fine-tuning epochs per round (default: 10).")
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=EVAL_EPISODES,
        help="Headless safety evaluation episodes (default: 100).",
    )
    parser.add_argument("--paths", nargs="*", default=None, help="Optional explicit session .npz paths.")
    args = parser.parse_args()

    learn_from_human(
        paths=args.paths,
        epochs=args.epochs,
        rounds=args.rounds,
        eval_episodes=args.eval_episodes,
    )


if __name__ == "__main__":
    main()

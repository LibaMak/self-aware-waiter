"""DQN policy network, replay buffer, training loop, and evaluation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from ml.config import (
    DQN_BATCH_SIZE,
    DQN_BUFFER_SIZE,
    DQN_CHECKPOINT,
    DQN_EPISODES,
    DQN_EPS_DECAY_EPISODES,
    DQN_EPS_END,
    DQN_EPS_START,
    DQN_GAMMA,
    DQN_GRAD_CLIP,
    DQN_HIDDEN,
    DQN_LR,
    DQN_REWARD_SCALE,
    DQN_TARGET_UPDATE_STEPS,
    DQN_TRAIN_FREQ,
    DQN_TRAIN_START,
    EVAL_BASE_SEED,
    EVAL_EPISODES,
    GLOBAL_SEED,
    N_ACTIONS,
    N_STATE,
    PLOTS_DIR,
    ensure_dirs,
    make_env,
)


class QNetwork(nn.Module):
    """MLP 9 -> 64 -> 64 -> 5 with ReLU activations."""

    def __init__(
        self,
        state_dim: int = N_STATE,
        action_dim: int = N_ACTIONS,
        hidden_dim: int = DQN_HIDDEN,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Fixed-capacity numpy ring buffer for fast CPU sampling."""

    def __init__(self, capacity: int = DQN_BUFFER_SIZE, state_dim: int = N_STATE) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = next_state
        self.dones[self.pos] = 1.0 if done else 0.0
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idxs = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.states[idxs]),
            torch.from_numpy(self.actions[idxs]),
            torch.from_numpy(self.rewards[idxs]),
            torch.from_numpy(self.next_states[idxs]),
            torch.from_numpy(self.dones[idxs]),
        )

    def __len__(self) -> int:
        return self.size


def load_dqn(path: Optional[Path] = None) -> QNetwork:
    """Load trained QNetwork weights onto CPU."""
    ckpt_path = Path(path) if path is not None else DQN_CHECKPOINT
    model = QNetwork()
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def select_dqn_action(model: QNetwork, state: np.ndarray) -> int:
    s_t = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0)
    q_vals = model(s_t)
    return int(torch.argmax(q_vals, dim=1).item())


def evaluate_policy_vs_random(
    model: QNetwork,
    n_episodes: int = EVAL_EPISODES,
    base_seed: int = EVAL_BASE_SEED,
) -> Dict[str, float]:
    """Evaluate trained DQN against a uniform random policy over n_episodes."""
    model.eval()
    dqn_rewards: List[float] = []
    rand_rewards: List[float] = []

    for ep in range(n_episodes):
        seed = base_seed + ep

        # Random
        env_r = make_env(seed=seed)
        env_r.reset(seed=seed)
        rng = np.random.default_rng(seed + 77777)
        tot_r = 0.0
        done = False
        while not done:
            _, r, done, _ = env_r.step(int(rng.integers(0, N_ACTIONS)))
            tot_r += r
        rand_rewards.append(tot_r)

        # DQN
        env_d = make_env(seed=seed)
        state = env_d.reset(seed=seed)
        tot_d = 0.0
        done = False
        while not done:
            action = select_dqn_action(model, state)
            state, r, done, _ = env_d.step(action)
            tot_d += r
        dqn_rewards.append(tot_d)

    avg_rand = float(np.mean(rand_rewards))
    avg_dqn = float(np.mean(dqn_rewards))
    gain_pct = (
        ((avg_dqn - avg_rand) / abs(avg_rand) * 100.0) if abs(avg_rand) > 1e-6 else 100.0
    )
    return {
        "random_avg": avg_rand,
        "dqn_avg": avg_dqn,
        "gain_pct": gain_pct,
    }


def train_dqn(
    episodes: int = DQN_EPISODES,
    seed: int = GLOBAL_SEED,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, float]:
    """Train a DQN agent on CPU, save checkpoint and reward curve, and evaluate vs random."""
    ensure_dirs()
    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else DQN_CHECKPOINT

    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    policy_net = QNetwork()
    target_net = QNetwork()
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=DQN_LR)
    criterion = nn.SmoothL1Loss()
    buffer = ReplayBuffer(DQN_BUFFER_SIZE, N_STATE)

    ep_rewards: List[float] = []
    global_step = 0
    best_eval_avg = -1e9
    best_state_dict = None

    for ep in range(episodes):
        env = make_env(seed=seed + ep * 13)
        state = env.reset(seed=seed + ep * 13)
        if hasattr(env, "set_difficulty"):
            env.set_difficulty(int(rng.choice((0, 3, 6, 9, 12))))
        ep_reward = 0.0
        done = False

        frac = min(1.0, ep / max(1, DQN_EPS_DECAY_EPISODES))
        eps = DQN_EPS_START + frac * (DQN_EPS_END - DQN_EPS_START)

        while not done:
            global_step += 1
            if rng.random() < eps:
                action = int(rng.integers(0, N_ACTIONS))
            else:
                action = select_dqn_action(policy_net, state)

            next_state, reward, done, _ = env.step(action)
            ep_reward += reward
            buffer.push(state, action, reward * DQN_REWARD_SCALE, next_state, done)
            state = next_state

            if len(buffer) >= DQN_TRAIN_START and global_step % DQN_TRAIN_FREQ == 0:
                s_b, a_b, r_b, ns_b, d_b = buffer.sample(DQN_BATCH_SIZE, rng)
                q_pred = policy_net(s_b).gather(1, a_b.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    # Double DQN target reduces overestimation bias
                    next_actions = policy_net(ns_b).argmax(dim=1, keepdim=True)
                    next_q = target_net(ns_b).gather(1, next_actions).squeeze(1)
                    q_target = r_b + DQN_GAMMA * (1.0 - d_b) * next_q

                loss = criterion(q_pred, q_target)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy_net.parameters(), DQN_GRAD_CLIP)
                optimizer.step()

            if global_step % DQN_TARGET_UPDATE_STEPS == 0:
                target_net.load_state_dict(policy_net.state_dict())

        ep_rewards.append(ep_reward)

        # Periodic quick validation to keep the best checkpoint
        if (ep + 1) % 75 == 0 or ep == episodes - 1:
            quick_eval = evaluate_policy_vs_random(policy_net, n_episodes=20, base_seed=9000)
            if quick_eval["dqn_avg"] > best_eval_avg:
                best_eval_avg = quick_eval["dqn_avg"]
                best_state_dict = {k: v.cpu().clone() for k, v in policy_net.state_dict().items()}
            recent = float(np.mean(ep_rewards[-25:]))
            print(
                f"[DQN] ep {ep + 1:3d}/{episodes} | eps={eps:.2f} | "
                f"train_ma25={recent:6.1f} | val20={quick_eval['dqn_avg']:6.1f}"
            )

    if best_state_dict is not None:
        policy_net.load_state_dict(best_state_dict)

    torch.save(policy_net.state_dict(), ckpt_path)

    # Save training curve plot
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ep_rewards, alpha=0.35, color="#3B82F6", label="Episode reward")
    if len(ep_rewards) >= 20:
        kernel = np.ones(20) / 20.0
        ma = np.convolve(ep_rewards, kernel, mode="valid")
        ax.plot(range(19, len(ep_rewards)), ma, color="#1D4ED8", linewidth=2.0, label="20-ep moving avg")
    ax.set_title("DQN Training Reward Curve")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "dqn_reward.png", dpi=140)
    plt.close(fig)

    metrics = evaluate_policy_vs_random(policy_net, n_episodes=EVAL_EPISODES, base_seed=EVAL_BASE_SEED)
    print(
        f"[DQN Eval 100 ep] Random avg: {metrics['random_avg']:.2f} | "
        f"DQN avg: {metrics['dqn_avg']:.2f} | Improvement: {metrics['gain_pct']:+.1f}%"
    )
    return metrics


if __name__ == "__main__":
    train_dqn()

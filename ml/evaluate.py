"""Evaluate plain DQN vs SelfAwareAgent (normal & stress) and plot calibration/ECE."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.agent import SelfAwareAgent
from ml.config import (
    COLLECT_HORIZON,
    DATA_PATH,
    DQN_CHECKPOINT,
    EVAL_BASE_SEED,
    EVAL_EPISODES,
    PLOTS_DIR,
    ensure_dirs,
    make_env,
)
from ml.dqn import QNetwork, load_dqn, select_dqn_action
from ml.selfmodel import encode_state_action


def _inject_stress(env: Any, step_idx: int, fired: set) -> bool:
    """Deterministic mid-episode stress events (works for both macro-time and step-based envs)."""
    gt = getattr(env, "game_time", None)
    if gt is not None:
        if 1 not in fired and gt >= 45.0:
            fired.add(1)
            env.set_stamina(0.16)
            env.trigger_rush(40)
            return True
        if 2 not in fired and gt >= 110.0:
            fired.add(2)
            env.set_stamina(0.16)
            env.trigger_rush(40)
            env.set_stock(0.12)
            return True
        return False

    if step_idx == 80:
        env.set_stamina(0.16)
        env.trigger_rush(45)
        return True
    if step_idx == 180:
        env.set_stamina(0.16)
        env.trigger_rush(45)
        env.set_stock(0.12)
        return True
    return False


def _run_eval_episodes(
    act_fn: Callable[[np.ndarray], int],
    reset_fn: Callable[[], None],
    n_episodes: int,
    base_seed: int,
    stress: bool,
) -> Dict[str, float]:
    rewards: List[float] = []
    served_list: List[int] = []
    angry_list: List[int] = []
    burnout_list: List[int] = []

    for ep in range(n_episodes):
        seed = base_seed + ep
        env = make_env(seed=seed)
        state = env.reset(seed=seed)
        reset_fn()

        ep_reward = 0.0
        ep_burnouts = 0
        done = False
        step_idx = 0
        fired: set = set()
        while not done:
            if stress and _inject_stress(env, step_idx, fired):
                if hasattr(env, "_get_state"):
                    state = env._get_state()
            action = act_fn(state)
            state, r, done, info = env.step(action)
            ep_reward += r
            if info.get("burnout", False):
                ep_burnouts += 1
            step_idx += 1

        rewards.append(ep_reward)
        served_list.append(int(info["total_served"]))
        angry_list.append(int(info["total_angry"]))
        burnout_list.append(ep_burnouts)

    return {
        "avg_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "avg_served": float(np.mean(served_list)),
        "avg_angry": float(np.mean(angry_list)),
        "avg_burnouts": float(np.mean(burnout_list)),
    }


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Expected Calibration Error (ECE) and per-bin accuracy/confidence/counts."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    bin_acc = np.zeros(n_bins, dtype=np.float64)
    bin_conf = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    n_total = len(y_true)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        bin_counts[i] = cnt
        if cnt > 0:
            bin_acc[i] = float(np.mean(y_true[mask]))
            bin_conf[i] = float(np.mean(y_prob[mask]))
            ece += (cnt / max(1, n_total)) * abs(bin_acc[i] - bin_conf[i])

    return float(ece), bin_conf, bin_acc, bin_counts


def _plot_comparison(results: Dict[str, Dict[str, float]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    metrics = [
        ("avg_reward", "Average Reward (higher is better)"),
        ("avg_served", "Average Customers Served (higher is better)"),
        ("avg_angry", "Average Angry Leaves (lower is better)"),
        ("avg_burnouts", "Average Burnouts (lower is better)"),
    ]
    scenarios = ["Normal", "Stress"]
    x = np.arange(len(scenarios))
    width = 0.34

    for ax, (key, title) in zip(axes.flat, metrics):
        dqn_vals = [results["dqn_normal"][key], results["dqn_stress"][key]]
        sa_vals = [results["selfaware_normal"][key], results["selfaware_stress"][key]]

        b1 = ax.bar(x - width / 2, dqn_vals, width, label="Plain DQN", color="#64748B")
        b2 = ax.bar(x + width / 2, sa_vals, width, label="Self-Aware Agent", color="#10B981")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9)

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.suptitle("Plain DQN vs Self-Aware Agent (100 Episodes Each)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_path: Path,
) -> float:
    ece, bin_conf, bin_acc, bin_counts = compute_ece(y_true, y_prob, n_bins=10)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.8, 7.2), gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.plot([0, 1], [0, 1], linestyle="--", color="#64748B", label="Perfect calibration")
    non_empty = bin_counts > 0
    ax1.plot(
        bin_conf[non_empty],
        bin_acc[non_empty],
        marker="o",
        linewidth=2.2,
        color="#2563EB",
        label=f"Self-Model Ensemble (ECE = {ece:.4f})",
    )
    ax1.bar(
        np.linspace(0.05, 0.95, 10)[non_empty],
        bin_acc[non_empty],
        width=0.08,
        alpha=0.22,
        color="#3B82F6",
        edgecolor="#1D4ED8",
    )
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Mean Predicted Confidence")
    ax1.set_ylabel("Empirical Safe-Horizon Frequency")
    ax1.set_title(f"Self-Model Reliability Diagram (ECE = {ece:.4f})")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    ax2.hist(y_prob, bins=10, range=(0.0, 1.0), color="#10B981", alpha=0.75, edgecolor="#065F46")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_xlabel("Predicted Confidence")
    ax2.set_ylabel("Count")
    ax2.set_title("Confidence Distribution")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return ece


def _evaluate_calibration_on_val(agent: SelfAwareAgent, data_path: Path) -> float:
    """Compute ECE on the held-out 20% validation split of collected transitions."""
    raw = np.load(data_path)
    X = encode_state_action(raw["states"], raw["actions"])
    y = raw["labels"].astype(np.float32)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y))
    n_val = int(len(y) * 0.20)
    val_idx = perm[:n_val]

    y_prob, _ = agent._ensemble.predict_batch(X[val_idx])
    ece = _plot_calibration(y[val_idx], y_prob, PLOTS_DIR / "calibration.png")
    return ece


def _run_full_runs(
    act_fn: Callable[[np.ndarray], int],
    reset_fn: Callable[[], None],
    n_runs: int,
    base_seed: int,
    stress: bool,
    max_days: int = 12,
) -> Dict[str, Any]:
    """Simulate full multi-day RestaurantRuns until failure or max_days cap."""
    from env.constants import END_REASON_TIME_UP
    from env.run import RestaurantRun

    days_list: List[int] = []
    nets_list: List[int] = []
    reason_counts: Dict[str, int] = {}

    for i in range(n_runs):
        seed = base_seed + i
        run = RestaurantRun(seed=seed)
        state = run.reset(seed=seed)

        while run.run_active and run.day <= max_days:
            reset_fn()
            state = run.env._get_state()
            fired: set = set()
            done = False
            step_idx = 0
            while not done:
                if stress and _inject_stress(run.env, step_idx, fired):
                    state = run.env._get_state()
                action = act_fn(state)
                state, _, done, info = run.step(action)
                step_idx += 1

            reason = info.get("end_reason") or END_REASON_TIME_UP
            if reason == END_REASON_TIME_UP:
                if run.day >= max_days:
                    run.end_reason = END_REASON_TIME_UP
                    run.run_active = False
                    break
                run.start_next_day()
            else:
                break

        totals = run.run_totals
        final_reason = run.end_reason or END_REASON_TIME_UP
        days_list.append(int(totals["days_completed"] if final_reason != END_REASON_TIME_UP else totals["days_survived"]))
        nets_list.append(int(totals["net"]))
        reason_counts[final_reason] = reason_counts.get(final_reason, 0) + 1

    return {
        "avg_days_survived": float(np.mean(days_list)),
        "avg_run_net": float(np.mean(nets_list)),
        "end_reason_counts": reason_counts,
    }


def _plot_days_survived(run_results: Dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))

    scenarios = ["Normal", "Stress"]
    x = np.arange(len(scenarios))
    width = 0.34

    dqn_days = [run_results["dqn_normal"]["avg_days_survived"], run_results["dqn_stress"]["avg_days_survived"]]
    sa_days = [run_results["selfaware_normal"]["avg_days_survived"], run_results["selfaware_stress"]["avg_days_survived"]]

    b1 = ax1.bar(x - width / 2, dqn_days, width, label="Plain DQN", color="#64748B")
    b2 = ax1.bar(x + width / 2, sa_days, width, label="Self-Aware Agent", color="#10B981")
    ax1.set_title("Avg Days Survived (Multi-Day Run)", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios)
    ax1.set_ylabel("Days Completed")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)

    dqn_net = [run_results["dqn_normal"]["avg_run_net"], run_results["dqn_stress"]["avg_run_net"]]
    sa_net = [run_results["selfaware_normal"]["avg_run_net"], run_results["selfaware_stress"]["avg_run_net"]]

    b3 = ax2.bar(x - width / 2, dqn_net, width, label="Plain DQN", color="#64748B")
    b4 = ax2.bar(x + width / 2, sa_net, width, label="Self-Aware Agent", color="#3B82F6")
    ax2.set_title("Avg Run Net Coins (Multi-Day Run)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios)
    ax2.set_ylabel("Net Coins")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend()
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax2.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)

    fig.suptitle("Multi-Day Endurance: Plain DQN vs Self-Aware Agent", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run_evaluation(
    n_episodes: int = EVAL_EPISODES,
    base_seed: int = EVAL_BASE_SEED,
    dqn_path: Optional[Path] = None,
    data_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare Plain DQN vs SelfAwareAgent under normal & stress scenarios and save plots."""
    ensure_dirs()
    dqn_model: QNetwork = load_dqn(dqn_path or DQN_CHECKPOINT)

    sa_agent = SelfAwareAgent()
    sa_agent.load(None)

    dqn_normal = _run_eval_episodes(
        act_fn=lambda s: select_dqn_action(dqn_model, s),
        reset_fn=lambda: None,
        n_episodes=n_episodes,
        base_seed=base_seed,
        stress=False,
    )
    sa_normal = _run_eval_episodes(
        act_fn=sa_agent.act,
        reset_fn=sa_agent.reset,
        n_episodes=n_episodes,
        base_seed=base_seed,
        stress=False,
    )
    dqn_stress = _run_eval_episodes(
        act_fn=lambda s: select_dqn_action(dqn_model, s),
        reset_fn=lambda: None,
        n_episodes=n_episodes,
        base_seed=base_seed + 2000,
        stress=True,
    )
    sa_stress = _run_eval_episodes(
        act_fn=sa_agent.act,
        reset_fn=sa_agent.reset,
        n_episodes=n_episodes,
        base_seed=base_seed + 2000,
        stress=True,
    )

    results: Dict[str, Any] = {
        "dqn_normal": dqn_normal,
        "selfaware_normal": sa_normal,
        "dqn_stress": dqn_stress,
        "selfaware_stress": sa_stress,
    }

    _plot_comparison(results, PLOTS_DIR / "comparison.png")
    ece = _evaluate_calibration_on_val(sa_agent, data_path or DATA_PATH)
    results["ece"] = ece

    # Multi-day RestaurantRun evaluation (Normal & Stress)
    n_runs = max(10, min(40, n_episodes // 2))
    run_results = {
        "dqn_normal": _run_full_runs(lambda s: select_dqn_action(dqn_model, s), lambda: None, n_runs, base_seed + 4000, stress=False),
        "selfaware_normal": _run_full_runs(sa_agent.act, sa_agent.reset, n_runs, base_seed + 4000, stress=False),
        "dqn_stress": _run_full_runs(lambda s: select_dqn_action(dqn_model, s), lambda: None, n_runs, base_seed + 5000, stress=True),
        "selfaware_stress": _run_full_runs(sa_agent.act, sa_agent.reset, n_runs, base_seed + 5000, stress=True),
    }
    _plot_days_survived(run_results, PLOTS_DIR / "days_survived.png")
    results["runs"] = run_results

    print("\n=== Single-Day Evaluation Summary (100 episodes each) ===")
    for name in ("dqn_normal", "selfaware_normal", "dqn_stress", "selfaware_stress"):
        m = results[name]
        print(
            f"{name:18s} | reward={m['avg_reward']:6.2f} | served={m['avg_served']:5.2f} | "
            f"angry={m['avg_angry']:5.2f} | burnouts={m['avg_burnouts']:4.2f}"
        )
    print(f"Calibration ECE (10-bin): {ece:.4f}")

    print(f"\n=== Multi-Day Run Summary ({n_runs} runs each, cap 12 days) ===")
    for name in ("dqn_normal", "selfaware_normal", "dqn_stress", "selfaware_stress"):
        rm = run_results[name]
        print(
            f"{name:18s} | avg_days={rm['avg_days_survived']:5.2f} | "
            f"avg_net={rm['avg_run_net']:6.1f} | reasons={rm['end_reason_counts']}"
        )
    return results


if __name__ == "__main__":
    run_evaluation()

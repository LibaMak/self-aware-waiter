"""Pytest suite for RestaurantEnv and heuristic baseline."""

from __future__ import annotations

import ast
from pathlib import Path
import numpy as np
import pytest

from env.heuristic_agent import heuristic_action
from env.restaurant_env import (
    ACTION_CALL_HELPER,
    ACTION_CLEAN,
    ACTION_REST,
    ACTION_SERVE,
    ACTION_TAKE_ORDER,
    EPISODE_LEN,
    N_ACTIONS,
    N_STATE,
    RestaurantEnv,
)


def test_no_pygame_import_in_env() -> None:
    env_dir = Path(__file__).resolve().parent.parent / "env"
    for py_file in env_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("pygame"), f"pygame imported in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("pygame"), f"pygame imported in {py_file}"


def test_constants_and_state_shape_range() -> None:
    assert N_STATE == 9
    assert N_ACTIONS == 5
    assert EPISODE_LEN == 300
    assert RestaurantEnv.N_STATE == 9
    assert RestaurantEnv.N_ACTIONS == 5
    assert RestaurantEnv.EPISODE_LEN == 300

    env = RestaurantEnv(seed=42)
    state = env.reset(seed=42)
    assert isinstance(state, np.ndarray)
    assert state.dtype == np.float32
    assert state.shape == (9,)
    assert np.all(state >= 0.0) and np.all(state <= 1.0)

    rng = np.random.default_rng(123)
    for _ in range(50):
        action = int(rng.integers(0, N_ACTIONS))
        next_state, reward, done, info = env.step(action)
        assert isinstance(next_state, np.ndarray)
        assert next_state.dtype == np.float32
        assert next_state.shape == (9,)
        assert np.all(next_state >= 0.0) and np.all(next_state <= 1.0)
        assert isinstance(reward, float)
        assert isinstance(done, bool)
        for key in ("served", "angry_left", "burnout", "t", "total_served", "total_angry"):
            assert key in info


def test_determinism_with_same_seed() -> None:
    env1 = RestaurantEnv(seed=777)
    env2 = RestaurantEnv(seed=777)
    s1 = env1.reset(seed=777)
    s2 = env2.reset(seed=777)
    assert np.array_equal(s1, s2)

    actions = [0, 1, 2, 3, 4, 0, 1, 1, 2, 3] * 30
    for a in actions:
        ns1, r1, d1, i1 = env1.step(a)
        ns2, r2, d2, i2 = env2.step(a)
        assert np.array_equal(ns1, ns2)
        assert r1 == pytest.approx(r2)
        assert d1 == d2
        assert i1 == i2


def test_all_actions_never_crash_1000_steps() -> None:
    env = RestaurantEnv(seed=101)
    rng = np.random.default_rng(202)
    env.reset(seed=101)
    for step_idx in range(1000):
        action = int(rng.integers(0, N_ACTIONS))
        state, reward, done, info = env.step(action)
        assert state.shape == (9,)
        assert np.all(state >= 0.0) and np.all(state <= 1.0)
        assert np.isfinite(reward)
        if done:
            env.reset(seed=101 + step_idx)


def test_episode_ends_at_300() -> None:
    env = RestaurantEnv(seed=7)
    state = env.reset(seed=7)
    done = False
    steps = 0
    while not done:
        steps += 1
        state, _, done, info = env.step(heuristic_action(state))
        assert info["t"] == steps
        assert "game_time" in info
        assert steps <= EPISODE_LEN
    assert done
    assert info["end_reason"] in ("TIME_UP", "STAMINA_DEPLETED", "TOO_MANY_ANGRY", "DIRTY_SHUTDOWN")
    if info["end_reason"] == "TIME_UP":
        assert info["t"] == EPISODE_LEN or info["game_time"] >= env.DAY_SECONDS


def test_reward_signs_and_stress_controls() -> None:
    env = RestaurantEnv(seed=12)
    env.reset(seed=12)

    # 1. Serving a customer yields positive reward (+10 serve)
    env.step(ACTION_TAKE_ORDER)
    _, reward_serve, _, info_serve = env.step(ACTION_SERVE)
    assert info_serve["served"] >= 1
    assert reward_serve > 5.0

    # 2. Invalid action (clean when no dirty table) gives negative reward
    _, reward_invalid, _, _ = env.step(ACTION_CLEAN)
    assert reward_invalid < 0.0

    # 3. Burnout triggers -20 penalty, sets burnout=True, and ends day (STAMINA_DEPLETED)
    env.set_stamina(0.01)
    env.trigger_rush(duration=20)
    _, reward_burnout, done_b, info_burnout = env.step(ACTION_TAKE_ORDER)
    if not info_burnout["burnout"]:
        env.set_stamina(0.01)
        _, reward_burnout, done_b, info_burnout = env.step(ACTION_SERVE)
    assert info_burnout["burnout"] is True
    assert done_b is True
    assert info_burnout["end_reason"] == "STAMINA_DEPLETED"
    assert reward_burnout <= -15.0

    # 4. Low stock delays food preparation
    env.reset(seed=12)
    env.set_stock(0.05)
    env.step(ACTION_TAKE_ORDER)
    waiting_food = [tb for tb in env.tables if tb.state == "waiting_food"]
    assert len(waiting_food) >= 1
    assert any(not tb.food_ready for tb in waiting_food)

    # 5. Angry leave gives strong negative reward
    env.reset(seed=12)
    angry_seen = False
    for _ in range(120):
        _, r, done, info = env.step(ACTION_REST)
        if info["angry_left"] > 0:
            assert r <= -10.0
            angry_seen = True
            break
        if done:
            break
    assert angry_seen

    # 6. Helper activates for 5s with 20s cooldown
    env.reset(seed=12)
    env.step(ACTION_CALL_HELPER)
    assert env.helper_active
    assert env.helper_cooldown > 0


def test_heuristic_beats_random_by_40_percent() -> None:
    n_episodes = 100
    random_rewards = []
    heuristic_rewards = []

    for ep in range(n_episodes):
        seed = 1000 + ep

        # Random agent
        env_r = RestaurantEnv(seed=seed)
        env_r.reset(seed=seed)
        rng = np.random.default_rng(seed + 9999)
        total_r = 0.0
        done = False
        while not done:
            _, r, done, _ = env_r.step(int(rng.integers(0, N_ACTIONS)))
            total_r += r
        random_rewards.append(total_r)

        # Heuristic agent
        env_h = RestaurantEnv(seed=seed)
        state = env_h.reset(seed=seed)
        total_h = 0.0
        done = False
        while not done:
            action = heuristic_action(state)
            state, r, done, _ = env_h.step(action)
            total_h += r
        heuristic_rewards.append(total_h)

    avg_random = float(np.mean(random_rewards))
    avg_heuristic = float(np.mean(heuristic_rewards))
    print(f"\n[Balance Check] 100-episode avg reward -> Random: {avg_random:.2f}, Heuristic: {avg_heuristic:.2f}")

    # Must beat random by at least 40% (works for both positive and negative random_avg)
    threshold = avg_random * 1.4 if avg_random > 0 else avg_random + 0.4 * abs(avg_random)
    assert avg_heuristic > threshold, (
        f"Heuristic ({avg_heuristic:.2f}) did not beat Random ({avg_random:.2f}) by >=40% "
        f"(threshold {threshold:.2f})"
    )
    assert avg_heuristic > 0.0

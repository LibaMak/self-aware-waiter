"""Pytest suite for DummyEnv contract and SelfAwareAgent API."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from ml.agent import SelfAwareAgent
from ml.config import (
    CHECKPOINT_DIR,
    DQN_CHECKPOINT,
    ENSEMBLE_SEEDS,
    EPISODE_LEN,
    N_ACTIONS,
    N_STATE,
    make_env,
)
from ml.dqn import QNetwork
from ml.dummy_env import DummyEnv
from ml.selfmodel import SelfModelMLP


def test_dummy_env_contract_and_ranges() -> None:
    assert DummyEnv.N_STATE == 9
    assert DummyEnv.N_ACTIONS == 5
    assert DummyEnv.EPISODE_LEN == 300

    env = DummyEnv(seed=42)
    state = env.reset(seed=42)
    assert isinstance(state, np.ndarray)
    assert state.dtype == np.float32
    assert state.shape == (N_STATE,)
    assert np.all(state >= 0.0) and np.all(state <= 1.0)

    env.trigger_rush(30)
    env.set_stamina(0.25)
    env.set_stock(0.15)

    for step_idx in range(1, EPISODE_LEN + 1):
        ns, r, done, info = env.step(step_idx % N_ACTIONS)
        assert ns.dtype == np.float32
        assert ns.shape == (N_STATE,)
        assert np.all(ns >= 0.0) and np.all(ns <= 1.0)
        assert isinstance(r, float) and np.isfinite(r)
        assert isinstance(done, bool)
        for key in ("served", "angry_left", "burnout", "t", "total_served", "total_angry"):
            assert key in info
        assert info["t"] == step_idx
        if step_idx < EPISODE_LEN:
            assert not done
        else:
            assert done


def test_dummy_env_determinism() -> None:
    e1 = DummyEnv(seed=123)
    e2 = DummyEnv(seed=123)
    s1 = e1.reset(seed=123)
    s2 = e2.reset(seed=123)
    assert np.array_equal(s1, s2)

    for a in [0, 1, 2, 3, 4] * 40:
        ns1, r1, d1, i1 = e1.step(a)
        ns2, r2, d2, i2 = e2.step(a)
        assert np.array_equal(ns1, ns2)
        assert r1 == pytest.approx(r2)
        assert d1 == d2
        assert i1 == i2


def test_dummy_env_all_5_actions_1000_steps() -> None:
    env = DummyEnv(seed=99)
    rng = np.random.default_rng(99)
    env.reset(seed=99)
    for i in range(1000):
        a = int(rng.integers(0, N_ACTIONS))
        s, r, done, _ = env.step(a)
        assert s.shape == (N_STATE,)
        assert np.all(s >= 0.0) and np.all(s <= 1.0)
        assert np.isfinite(r)
        if done:
            env.reset(seed=99 + i)


def test_make_env_helper() -> None:
    env = make_env(seed=7)
    s = env.reset(seed=7)
    assert s.shape == (N_STATE,)
    assert s.dtype == np.float32


def test_self_aware_agent_api(tmp_path: Path) -> None:
    # Use real checkpoints if trained; otherwise create temporary valid checkpoints
    has_real = DQN_CHECKPOINT.exists() and all(
        (CHECKPOINT_DIR / f"selfmodel_{i}.pt").exists() for i in range(len(ENSEMBLE_SEEDS))
    )
    if has_real:
        ckpt_dir = None
    else:
        ckpt_dir = str(tmp_path)
        torch.save(QNetwork().state_dict(), tmp_path / "dqn.pt")
        for i in range(len(ENSEMBLE_SEEDS)):
            torch.save(SelfModelMLP().state_dict(), tmp_path / f"selfmodel_{i}.pt")

    agent = SelfAwareAgent()
    agent.load(ckpt_dir)
    agent.reset()

    env = DummyEnv(seed=55)
    state = env.reset(seed=55)

    for _ in range(15):
        action = agent.act(state)
        assert isinstance(action, int)
        assert 0 <= action < N_ACTIONS

        mean, std = agent.confidence(state, action)
        assert isinstance(mean, float) and isinstance(std, float)
        assert 0.0 <= mean <= 1.0
        assert 0.0 <= std <= 1.0

        mode_str = agent.mode(state)
        assert mode_str in ("Normal", "Cautious", "Overloaded")

        explanation = agent.explain(state)
        assert isinstance(explanation, str) and len(explanation) > 5

        state, _, done, _ = env.step(action)
        if done:
            break

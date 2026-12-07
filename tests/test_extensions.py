"""Pytest suite for physical pathfinding, macro-actions, speed control (0.25x-4x), recording, and rollback."""

from __future__ import annotations

from pathlib import Path
import shutil
import numpy as np
import pytest

from env.grid import (
    BELL_TILE,
    PICKUP_TILE,
    REST_SEAT_TILE,
    SHARED_GRID,
    TABLE_SERVICE_TILES,
    TRASH_TILE,
)
from env.heuristic_agent import heuristic_action
from env.restaurant_env import (
    ACTION_CALL_HELPER,
    ACTION_CLEAN,
    ACTION_REST,
    ACTION_SERVE,
    ACTION_TAKE_ORDER,
    N_ACTIONS,
    N_STATE,
    SIM_DT,
    RestaurantEnv,
)
from ml.agent import SelfAwareAgent
from ml.config import CHECKPOINT_DIR, ENSEMBLE_SEEDS
from ml.learn_from_human import check_safety_gate, load_human_sessions
from ui.recorder import SessionRecorder
from ui.settings import (
    FAST_FORWARD_MULTIPLIER,
    MAX_AGENT_SPEED,
    MAX_PLAY_SPEED,
    MAX_TICKS_PER_FRAME,
    SimulationPacer,
)


def test_astar_pathfinding_avoids_tables_and_walls() -> None:
    stations = [PICKUP_TILE, BELL_TILE, TRASH_TILE, REST_SEAT_TILE, *TABLE_SERVICE_TILES]
    for s in stations:
        for g in stations:
            path = SHARED_GRID.find_path(s, g)
            assert len(path) >= 1
            assert path[-1] == g
            for tile in path:
                assert SHARED_GRID.is_walkable(tile[0], tile[1])
                assert tile not in SHARED_GRID.table_tiles
                assert tile not in SHARED_GRID.blocked


def test_physical_macro_actions_and_clean_rest_mechanics() -> None:
    env = RestaurantEnv(seed=21)
    env.reset(seed=21)

    # 1. Rest raises stamina ONLY when waiter walks to rest area
    env.set_stamina(0.35)
    start_pos = env.waiter_pos
    env.step(ACTION_REST)
    assert env.stamina >= 0.78
    # Waiter physically moved to REST_SEAT_TILE
    assert abs(env.waiter_pos[0] - (REST_SEAT_TILE[0] + 0.5)) < 1.0
    assert abs(env.waiter_pos[1] - (REST_SEAT_TILE[1] + 0.5)) < 1.0
    assert env.waiter_pos != start_pos

    # 2. Take order -> Serve -> wait until dirty -> Clean full chain (table clean + garbage in can)
    env.reset(seed=21)
    env.step(ACTION_TAKE_ORDER)
    assert any(tb.state == "waiting_food" for tb in env.tables)

    _, _, _, info_s = env.step(ACTION_SERVE)
    assert info_s["served"] >= 1

    # Advance until a table becomes dirty
    for _ in range(400):
        env._advance_world_tick(working=False, walking=False)
        if any(tb.state == "dirty" for tb in env.tables):
            break
    assert any(tb.state == "dirty" for tb in env.tables)

    trash_before = env.trash_level
    dirty_before = sum(1 for tb in env.tables if tb.state == "dirty")
    env.step(ACTION_CLEAN)
    dirty_after = sum(1 for tb in env.tables if tb.state == "dirty")
    assert dirty_after < dirty_before
    assert env.trash_level > trash_before
    assert env.waiter_carrying == "empty"


def test_step_iter_matches_step_exact() -> None:
    for act in (ACTION_TAKE_ORDER, ACTION_SERVE, ACTION_REST, ACTION_CALL_HELPER):
        e1 = RestaurantEnv(seed=33)
        e2 = RestaurantEnv(seed=33)
        e1.reset(seed=33)
        e2.reset(seed=33)
        if act == ACTION_REST:
            e1.set_stamina(0.4)
            e2.set_stamina(0.4)
        elif act == ACTION_SERVE:
            e1.step(ACTION_TAKE_ORDER)
            e2.step(ACTION_TAKE_ORDER)

        s1, r1, d1, i1 = e1.step(act)

        r2 = 0.0
        sv2 = 0
        ang2 = 0
        bo2 = False
        s2 = None
        d2 = False
        i2 = {}
        for s2, tr, d2, ti in e2.step_iter(act):
            r2 += tr
            sv2 += ti["served"]
            ang2 += ti["angry_left"]
            bo2 = bo2 or ti["burnout"]
            i2 = ti

        assert s2 is not None
        assert np.allclose(s1, s2, atol=1e-6)
        assert r1 == pytest.approx(r2, abs=1e-6)
        assert d1 == d2
        assert i1["served"] == sv2
        assert i1["angry_left"] == ang2
        assert i1["burnout"] == bo2
        assert i1["game_time"] == pytest.approx(i2["game_time"], abs=1e-6)


def test_speed_control_fake_clock_and_caps() -> None:
    # 1x: 1 game second takes 1 real second (20 ticks of 0.05s)
    p1 = SimulationPacer(mode="agent")
    assert p1.speed_multiplier == pytest.approx(1.0)
    ticks_1x = sum(p1.advance(1.0 / 30.0) for _ in range(30))
    assert ticks_1x * SIM_DT == pytest.approx(1.0, abs=0.05)

    # 2x: 1 game second takes 0.5 real seconds
    p1.set_speed_multiplier(2.0)
    p1.reset_accumulator()
    ticks_2x = sum(p1.advance(1.0 / 30.0) for _ in range(15))
    assert ticks_2x * SIM_DT == pytest.approx(1.0, abs=0.05)

    # 0.5x: 1 game second takes 2.0 real seconds
    p1.set_speed_multiplier(0.5)
    p1.reset_accumulator()
    ticks_half = sum(p1.advance(1.0 / 30.0) for _ in range(60))
    assert ticks_half * SIM_DT == pytest.approx(1.0, abs=0.05)

    # Play mode rejects speeds above 2x and ignores F fast-forward
    p_play = SimulationPacer(mode="play")
    assert p_play.set_speed_multiplier(4.0) == pytest.approx(MAX_PLAY_SPEED)
    assert p_play.cycle_speed(1) == pytest.approx(MAX_PLAY_SPEED)
    assert p_play.effective_speed(fast_forward=True) == pytest.approx(MAX_PLAY_SPEED)

    # Agent mode allows up to 4x and held F gives 8x
    p_ag = SimulationPacer(mode="agent")
    assert p_ag.set_speed_multiplier(9.0) == pytest.approx(MAX_AGENT_SPEED)
    assert p_ag.effective_speed(fast_forward=True) == pytest.approx(FAST_FORWARD_MULTIPLIER)
    assert p_ag.reset_speed() == pytest.approx(1.0)

    # Tick cap prevents > MAX_TICKS_PER_FRAME ticks in one huge frame spike
    p_cap = SimulationPacer(mode="agent")
    p_cap.set_speed_multiplier(4.0)
    n_ticks = p_cap.advance(5.0, fast_forward=True)
    assert n_ticks == MAX_TICKS_PER_FRAME


def test_identical_outcomes_across_speeds() -> None:
    """Same seed + same actions give identical final state at 0.25x, 1x, and 4x."""
    actions = [ACTION_TAKE_ORDER, ACTION_SERVE, ACTION_TAKE_ORDER, ACTION_SERVE, ACTION_REST]
    final_states = []

    for spd in (0.25, 1.0, 4.0):
        env = RestaurantEnv(seed=88)
        env.reset(seed=88)
        pacer = SimulationPacer(mode="agent")
        pacer.set_speed_multiplier(spd)

        act_idx = 0
        it = env.step_iter(actions[act_idx])
        state = env._get_state()

        while act_idx < len(actions):
            n_ticks = pacer.advance(1.0 / 30.0)
            for _ in range(n_ticks):
                try:
                    state, _, done, _ = next(it)
                    if done:
                        act_idx = len(actions)
                        break
                except StopIteration:
                    act_idx += 1
                    if act_idx >= len(actions):
                        break
                    it = env.step_iter(actions[act_idx])
        final_states.append(state)

    assert np.allclose(final_states[0], final_states[1], atol=1e-6)
    assert np.allclose(final_states[1], final_states[2], atol=1e-6)


def test_recording_shapes_and_idle_exclusion(tmp_path: Path) -> None:
    env = RestaurantEnv(seed=7)
    state = env.reset(seed=7)
    recorder = SessionRecorder(output_dir=tmp_path)

    for step_idx in range(25):
        action = heuristic_action(state)
        source = "human" if step_idx % 2 == 0 else "idle"
        next_state, r, done, info = env.step(action)
        recorder.record_step(state, action, r, next_state, done, info, source=source)
        state = next_state
        if done:
            break

    saved_path, n_human = recorder.save_session(day_num=1, mode="play")
    assert saved_path is not None and saved_path.exists()
    assert n_human > 0
    assert (tmp_path / "stats.csv").exists()

    data = np.load(saved_path)
    n_rec = len(data["actions"])
    assert data["states"].shape == (n_rec, N_STATE)
    assert data["states"].dtype == np.float32
    assert data["next_states"].shape == (n_rec, N_STATE)

    loaded = load_human_sessions([saved_path], min_bc_reward=-1e6)
    assert loaded["n_idle_excluded"] == int(np.sum(data["sources"] == "idle"))
    assert len(loaded["bc_actions"]) == n_human


def test_finetune_from_human_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_tmp = tmp_path / "checkpoints"
    ckpt_tmp.mkdir()
    for fname in ["dqn.pt"] + [f"selfmodel_{i}.pt" for i in range(len(ENSEMBLE_SEEDS))]:
        shutil.copy2(CHECKPOINT_DIR / fname, ckpt_tmp / fname)

    env = RestaurantEnv(seed=11)
    s = env.reset(seed=11)
    rec = SessionRecorder(output_dir=tmp_path / "human_data")
    for _ in range(30):
        a = heuristic_action(s)
        ns, r, done, info = env.step(a)
        rec.record_step(s, a, r, ns, done, info, source="human")
        s = ns
        if done:
            break
    session_path, _ = rec.save_session(day_num=1, mode="play", force=True)
    assert session_path is not None

    agent = SelfAwareAgent()
    agent.load(str(ckpt_tmp))

    old_m = {"avg_reward": 200.0, "avg_burnouts": 0.0, "avg_angry": 1.0}
    assert check_safety_gate(old_m, {"avg_reward": 150.0, "avg_burnouts": 0.0, "avg_angry": 1.0})[0] is False
    assert check_safety_gate(old_m, {"avg_reward": 205.0, "avg_burnouts": 0.0, "avg_angry": 1.0})[0] is True

    import ml.learn_from_human as lfh

    orig_dqn_bytes = (ckpt_tmp / "dqn.pt").read_bytes()
    calls = {"n": 0}

    def fake_eval(_agent, n_episodes=4, base_seed=0):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"avg_reward": 200.0, "normal_reward": 220.0, "stress_reward": 180.0, "avg_served": 20.0, "avg_angry": 1.0, "avg_burnouts": 0.0}
        return {"avg_reward": 100.0, "normal_reward": 110.0, "stress_reward": 90.0, "avg_served": 10.0, "avg_angry": 5.0, "avg_burnouts": 1.0}

    monkeypatch.setattr(lfh, "evaluate_agent_safety", fake_eval)
    res_rb = agent.finetune_from_human(
        paths=[session_path],
        epochs=1,
        rounds=1,
        eval_episodes=4,
        checkpoint_dir=ckpt_tmp,
        base_data_path=tmp_path / "no_base.npz",
        write_artifacts=False,
    )
    assert res_rb["ok"] is True
    assert res_rb["kept"] is False
    assert (ckpt_tmp / "dqn.pt").read_bytes() == orig_dqn_bytes

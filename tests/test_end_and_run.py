"""Pytest suite for Section H (End Reasons, Ledger, Warnings, Result Screens) & Section I (Endless Runs)."""

from __future__ import annotations

import os
import numpy as np
import pytest

from env.constants import (
    COIN_DAY_BONUS_BASE,
    DIRTY_SHUTDOWN_SECONDS,
    END_REASON_ANGRY,
    END_REASON_DIRTY,
    END_REASON_QUIT_AGENT,
    END_REASON_QUIT_PLAYER,
    END_REASON_STAMINA,
    END_REASON_TIME_UP,
    MAX_ANGRY_LEAVES,
    MAX_DIFFICULTY_LEVEL,
    OVERNIGHT_CLEANLINESS,
    OVERNIGHT_MIN_STAMINA,
    OVERNIGHT_STOCK,
)
from env.heuristic_agent import heuristic_action
from env.restaurant_env import (
    ACTION_CALL_HELPER,
    ACTION_CLEAN,
    ACTION_REST,
    ACTION_SERVE,
    ACTION_TAKE_ORDER,
    N_STATE,
    RestaurantEnv,
    SIM_DT,
)
from env.run import RestaurantRun
from ml.agent import SelfAwareAgent


def _check_ledger_invariants(ledger: dict, info: dict) -> None:
    items = ledger["items"]
    assert ledger["earned"] >= 0
    assert ledger["lost"] >= 0
    assert ledger["net"] == ledger["earned"] - ledger["lost"]
    assert sum(int(it["coins"]) for it in items) == ledger["net"]

    by_lbl = {it["label"]: it for it in items}
    if info["total_served"] > 0:
        assert by_lbl["Served customers"]["count"] == info["total_served"]
    if info["total_angry"] > 0:
        assert by_lbl["Angry leaves"]["count"] == info["total_angry"]


def test_all_four_end_reasons_and_ledger() -> None:
    # 1. TIME_UP (full day with heuristic + occasional helper/clean)
    env = RestaurantEnv(seed=42)
    s = env.reset(seed=42)
    done = False
    while not done:
        # Keep customers happy enough to finish the 180s day
        act = heuristic_action(s)
        s, _, done, info = env.step(act)
    # Force a clean TIME_UP day by ensuring no early angry failure if seed=42 succeeded
    if info["end_reason"] != END_REASON_TIME_UP:
        env = RestaurantEnv(seed=10)
        s = env.reset(seed=10)
        done = False
        while not done:
            # Periodic clean/serve/order
            s, _, done, info = env.step(heuristic_action(s))
            if env.total_angry >= 4:
                # Clear angry counter pressure via helper if available
                if env.helper_cooldown <= 0:
                    s, _, done, info = env.step(ACTION_CALL_HELPER)
    assert info["end_reason"] == END_REASON_TIME_UP
    assert len(info["end_message"]) > 5
    ledger_tu = info["ledger"]
    _check_ledger_invariants(ledger_tu, info)
    bonus_items = [it for it in ledger_tu["items"] if it["label"] == "Day-complete bonus"]
    assert len(bonus_items) == 1
    assert bonus_items[0]["coins"] == COIN_DAY_BONUS_BASE

    # 2. STAMINA_DEPLETED (force stamina low -> collapse)
    env = RestaurantEnv(seed=12)
    env.reset(seed=12)
    env.set_stamina(0.01)
    _, _, done, info = env.step(ACTION_TAKE_ORDER)
    assert done is True
    assert info["burnout"] is True
    assert info["end_reason"] == END_REASON_STAMINA
    assert "stamina" in info["end_message"].lower() or "collapsed" in info["end_message"].lower()
    _check_ledger_invariants(info["ledger"], info)
    assert not any(it["label"] == "Day-complete bonus" for it in info["ledger"]["items"])

    # 3. TOO_MANY_ANGRY (force 5 angry leaves)
    env = RestaurantEnv(seed=15)
    env.reset(seed=15)
    env.trigger_rush(60)
    done = False
    while not done:
        _, _, done, info = env.step(ACTION_CLEAN)  # ignore guests
        if info["end_reason"] == END_REASON_TOO_MANY_ANGRY if False else info["end_reason"] == END_REASON_ANGRY:
            break
    assert done is True
    assert info["total_angry"] >= MAX_ANGRY_LEAVES
    assert info["end_reason"] == END_REASON_ANGRY
    assert "angry" in info["end_message"].lower()
    _check_ledger_invariants(info["ledger"], info)
    assert not any(it["label"] == "Day-complete bonus" for it in info["ledger"]["items"])

    # 4. DIRTY_SHUTDOWN (hold cleanliness < 0.1 for 20s)
    env = RestaurantEnv(seed=20)
    env.reset(seed=20)
    env._cleanliness = 0.05
    ticks_needed = int(round(DIRTY_SHUTDOWN_SECONDS / SIM_DT)) + 2
    for _ in range(ticks_needed):
        env._cleanliness = 0.05
        # Keep guests calm so TOO_MANY_ANGRY doesn't fire first
        for tb in env._tables:
            if tb.customer is not None:
                tb.customer.patience = 50.0
        for c in env._queue:
            c.patience = 50.0
        env._advance_world_tick(working=False, walking=False, resting=True)
        if env._is_done():
            break
    info_d = env._make_info(0, 0, False)
    assert env._is_done() is True
    assert info_d["end_reason"] == END_REASON_DIRTY
    assert "dirty" in info_d["end_message"].lower()
    _check_ledger_invariants(info_d["ledger"], info_d)
    assert not any(it["label"] == "Day-complete bonus" for it in info_d["ledger"]["items"])


def test_restaurant_run_multi_day_and_reset() -> None:
    run = RestaurantRun(seed=101)
    s1 = run.reset(seed=101)
    assert s1.shape == (N_STATE,)
    assert run.day == 1
    assert run.run_active is True

    # Simulate Day 1 -> Day 2 -> Day 3 via TIME_UP
    run.env._game_time = run.env.DAY_SECONDS - SIM_DT
    run.env._advance_world_tick(working=False, walking=False, resting=True)
    info1 = run.env._make_info(0, 0, False)
    info1 = run._enrich_info(info1, True)
    assert info1["day"] == 1
    assert info1["end_reason"] == END_REASON_TIME_UP
    assert run.run_active is True

    # Overnight reset -> Day 2
    run.env._trash_level = 0.9
    run.env._stamina = 0.25
    s2 = run.start_next_day()
    assert s2.shape == (N_STATE,)
    assert run.day == 2
    assert run.env.difficulty == 1
    assert run.env.trash_level == pytest.approx(0.0)
    assert run.env.stamina >= OVERNIGHT_MIN_STAMINA
    assert run.env.cleanliness == pytest.approx(OVERNIGHT_CLEANLINESS)
    assert run.env.stock == pytest.approx(OVERNIGHT_STOCK)
    assert all(tb.state in ("free", "waiting_order") for tb in run.env.tables)

    # Complete Day 2 -> Day 3
    run.env._game_time = run.env.DAY_SECONDS - SIM_DT
    run.env._advance_world_tick(working=False, walking=False, resting=True)
    run._enrich_info(run.env._make_info(0, 0, False), True)
    s3 = run.start_next_day()
    assert s3.shape == (N_STATE,)
    assert run.day == 3
    assert run.env.difficulty == 2

    # Difficulty caps at MAX_DIFFICULTY_LEVEL (12)
    run.env.set_difficulty(99)
    assert run.env.difficulty == MAX_DIFFICULTY_LEVEL

    # Run totals add up across days
    assert sum(d["net"] for d in run.day_history) + run.env.coins == run.run_net

    # Failure ends the run
    run.env.set_stamina(0.01)
    _, _, done_f, info_f = run.step(ACTION_TAKE_ORDER)
    assert done_f is True
    assert info_f["end_reason"] == END_REASON_STAMINA
    assert run.run_active is False
    assert run.end_reason == END_REASON_STAMINA


def test_restaurant_run_determinism_and_quit() -> None:
    r1 = RestaurantRun(seed=55)
    r2 = RestaurantRun(seed=55)
    assert np.allclose(r1.reset(seed=55), r2.reset(seed=55))
    for a in (ACTION_TAKE_ORDER, ACTION_SERVE, ACTION_REST):
        s1, rw1, d1, i1 = r1.step(a)
        s2, rw2, d2, i2 = r2.step(a)
        assert np.allclose(s1, s2)
        assert rw1 == pytest.approx(rw2)
        assert d1 == d2
        assert i1["run_net"] == i2["run_net"]

    r1.quit_run(END_REASON_QUIT_PLAYER)
    assert r1.run_active is False
    assert r1.end_reason == END_REASON_QUIT_PLAYER

    r2.quit_run(END_REASON_QUIT_AGENT)
    assert r2.run_active is False
    assert r2.end_reason == END_REASON_QUIT_AGENT


def test_ui_scripted_overlays_and_3_days() -> None:
    """Headless pygame verification: 3 days in agent mode, overlays, quit popup, RUN OVER buttons."""
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame
    from ui.renderer import RestaurantRenderer

    renderer = RestaurantRenderer(headless=True)
    agent = SelfAwareAgent()
    agent.load(None)
    run = RestaurantRun(seed=77)
    state = run.reset(seed=77)

    try:
        # Advance across 3 days at high speed and render overlays
        for target_day in (1, 2, 3):
            assert run.day == target_day
            run.env._game_time = run.env.DAY_SECONDS - 2.0
            while not run.env._is_done():
                act = agent.act(state)
                for state, _, d, info in run.step_iter(act):
                    if d:
                        break
            assert info["end_reason"] in (END_REASON_TIME_UP, END_REASON_ANGRY, END_REASON_STAMINA, END_REASON_DIRTY)
            cm, cs = agent.confidence(state, 0)
            renderer.render(
                env=run.env,
                state=state,
                day_num=run.day,
                confidence_mean=cm,
                confidence_std=cs,
                mode_label=agent.mode(state),
                explanation=agent.explain(state),
                control_mode="agent",
                speed_multiplier=4.0,
                display_coins=run.run_net,
                warning_text="Warning: stamina low, go rest",
                warning_alpha=0.8,
                flip=False,
            )
            renderer.render_day_complete_overlay(run.day, run.day_history[-1], 2.5)
            if target_day < 3:
                state = run.start_next_day()

        # Test quit popup hit tests (Keep playing -> Yes)
        renderer.render_quit_confirm_overlay(run.day, run.run_net)
        assert renderer.hit_test_quit_popup(renderer.quit_no_rect.center) == "no"
        assert renderer.hit_test_quit_popup(renderer.quit_yes_rect.center) == "yes"
        assert renderer.hit_test_end_run_button(renderer.end_run_rect.center) is True

        # End run and render RUN OVER screen
        run.quit_run(END_REASON_QUIT_AGENT)
        renderer.render_run_over_overlay(
            end_reason=run.end_reason,
            end_message=run.end_message,
            player_label="Agent",
            run_totals=run.run_totals,
            ledger=run.get_aggregated_ledger(),
            day_history=run.day_history,
            is_new_record=True,
            agent_final_mode=agent.mode(state),
            agent_final_conf=0.75,
            agent_insight="What went right: survived 3 days cleanly.",
        )
        assert renderer.hit_test_result_button(renderer.result_buttons["play_again"].center) == "play_again"
        assert renderer.hit_test_result_button(renderer.result_buttons["watch_agent"].center) == "watch_agent"
        assert renderer.hit_test_result_button(renderer.result_buttons["main_menu"].center) == "main_menu"

        # Verify TAB handover mode rendering doesn't crash
        renderer.render(
            env=run.env,
            state=state,
            day_num=run.day,
            confidence_mean=0.8,
            confidence_std=0.05,
            mode_label="Normal",
            explanation="Manual hint",
            control_mode="play",
            nearby_prompt=run.env.get_nearby_prompt(),
        )
    finally:
        renderer.close()

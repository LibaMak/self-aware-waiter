"""Self-Aware Waiter CLI entry point (Endless Multi-Day Runs + Physical Gameplay).

Usage examples:
  python main.py                        # Start menu (Play, Watch Agent, Train From My Games, Quit)
  python main.py --mode play            # Walk with WASD/Arrows, interact with E (or click)
  python main.py --mode agent           # Watch trained SelfAwareAgent walk physically across days
  python main.py --mode agent --episodes 20 --headless
  python main.py --mode agent --episodes 1 --record
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
import importlib.util
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from utils.paths import is_frozen, user_data_dir

from env.constants import (
    END_MESSAGES,
    END_REASON_AGENT_CLOCK_OUT,
    END_REASON_ANGRY,
    END_REASON_DIRTY,
    END_REASON_QUIT_AGENT,
    END_REASON_QUIT_PLAYER,
    END_REASON_STAMINA,
    END_REASON_TIME_UP,
    WARN_ANGRY_COUNT,
    WARN_CLEANLINESS_THRESHOLD,
    WARN_STAMINA_THRESHOLD,
)
from env.heuristic_agent import heuristic_action
from env.restaurant_env import N_ACTIONS, RestaurantEnv, SIM_DT
from env.run import RestaurantRun
from ui.recorder import (
    HUMAN_DATA_DIR,
    SessionRecorder,
    save_day_stats_csv,
    save_run_stats_csv,
    update_highscore,
)
from ui.settings import (
    FPS,
    SimulationPacer,
    format_speed_label,
    load_agent_clock_out,
    load_saved_agent_speed,
    save_agent_clock_out,
    save_agent_speed,
)


def training_available() -> bool:
    """Training is only available in non-frozen developer builds with PyTorch."""
    if is_frozen():
        return False
    return importlib.util.find_spec("torch") is not None


def _enable_windows_dpi_awareness() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def load_self_aware_agent() -> Tuple[Any, bool]:
    """Load PyTorch agent in dev mode, or pure NumPy agent in frozen exe (never imports torch in exe)."""
    if training_available():
        try:
            from ml.agent import SelfAwareAgent  # type: ignore[import-not-found]

            agent = SelfAwareAgent()
            agent.load(None)
            return agent, True
        except Exception:
            pass

    try:
        from ml.np_agent import SelfAwareAgent as NpSelfAwareAgent

        agent = NpSelfAwareAgent()
        agent.load(None)
        return agent, True
    except Exception:
        from ui.fake_model import FakeSelfAwareAgent

        agent = FakeSelfAwareAgent()
        agent.load(None)
        return agent, False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-Aware Waiter physical restaurant simulator")
    parser.add_argument(
        "--mode",
        choices=("menu", "play", "manual", "random", "heuristic", "agent"),
        default="menu",
        help="Control mode: menu (default), play (alias: manual), agent, heuristic, or random.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of days for headless/record runs (default: 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for deterministic runs (default: 42).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening a display window (SDL_VIDEODRIVER=dummy) and print metrics.",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Save PNG screenshots periodically into assets/shots/.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=FPS,
        help=f"Target visual frame rate (default: {FPS}).",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run a short headless agent self-test, verify no torch/matplotlib, print OK.",
    )
    parser.add_argument(
        "--selftest-gui",
        action="store_true",
        help="Run a ~20s automated GUI self-test (Play, Watch Agent, Result screen, saves).",
    )
    return parser.parse_args()


def _select_ai_action(
    mode: str,
    state: np.ndarray,
    agent: Any,
    rng: np.random.Generator,
) -> int:
    if mode == "random":
        return int(rng.integers(0, N_ACTIONS))
    if mode == "heuristic":
        return int(heuristic_action(state))
    return int(agent.act(state))


def run_headless_only(args: argparse.Namespace, agent: Any, using_real_ml: bool) -> None:
    """Fast headless execution with no rendering and no speed waiting."""
    mode = "agent" if args.mode == "menu" else args.mode
    rewards: List[float] = []
    served_list: List[int] = []
    angry_list: List[int] = []
    burnout_list: List[int] = []

    print(
        f"[Headless] mode={mode} episodes={args.episodes} seed={args.seed} "
        f"model={'ml.agent.SelfAwareAgent' if using_real_ml else 'ui.fake_model.FakeSelfAwareAgent'}"
    )

    for ep in range(args.episodes):
        ep_seed = args.seed + ep
        env = RestaurantEnv(seed=ep_seed)
        state = env.reset(seed=ep_seed)
        agent.reset()
        rng = np.random.default_rng(ep_seed + 10000)

        ep_reward = 0.0
        done = False
        while not done:
            if mode in ("play", "manual"):
                action = int(agent.act(state))
            else:
                action = _select_ai_action(mode, state, agent, rng)
            state, r, done, info = env.step(action)
            ep_reward += r

        rewards.append(ep_reward)
        served_list.append(info["total_served"])
        angry_list.append(info["total_angry"])
        burnout_list.append(env.total_burnouts)

    print(
        f"Results ({mode}, {args.episodes} ep): "
        f"avg_reward={np.mean(rewards):.2f} (std={np.std(rewards):.2f}) | "
        f"avg_served={np.mean(served_list):.2f} | "
        f"avg_angry={np.mean(angry_list):.2f} | "
        f"avg_burnouts={np.mean(burnout_list):.2f}"
    )


def _player_labels(used_human: bool, used_agent: bool, fallback_mode: str) -> Tuple[str, str]:
    if used_human and used_agent:
        return "mixed", "You + Agent"
    if used_human or fallback_mode in ("play", "manual"):
        return "human", "You"
    return "agent", "Agent"


def _build_agent_insight(
    end_reason: str,
    conf_at_low_stamina: Optional[float],
    final_conf: float,
    final_mode: str,
) -> str:
    if end_reason == END_REASON_STAMINA:
        c_pct = int(round((conf_at_low_stamina if conf_at_low_stamina is not None else final_conf) * 100))
        return f"What went wrong: Agent rested too late (confidence was {c_pct}% when stamina got low)."
    if end_reason == END_REASON_TOO_MANY_ANGRY if False else end_reason == END_REASON_ANGRY:
        return f"What went wrong: Queue/tables backed up; final mode was {final_mode} ({int(round(final_conf * 100))}% conf)."
    if end_reason == END_REASON_DIRTY:
        return "What went wrong: Dirty tables and full trash stayed uncleaned below 10% hygiene for 20s."
    if end_reason == END_REASON_TIME_UP:
        return f"What went right: Finished day safely in {final_mode} mode ({int(round(final_conf * 100))}% conf)."
    return f"Agent status at stop: {final_mode} mode ({int(round(final_conf * 100))}% confidence)."


def _run_endless_gameplay(
    renderer: Any,
    args: argparse.Namespace,
    start_mode: str,
    agent: Any,
    using_real_ml: bool,
    from_menu: bool = False,
) -> str:
    """Run endless multi-day loop. Returns 'menu' or 'quit'."""
    import pygame

    shots_dir = Path("assets") / "shots"
    if args.record:
        shots_dir.mkdir(parents=True, exist_ok=True)

    current_start_mode = "play" if start_mode == "manual" else start_mode
    run_counter = 0

    while True:
        run_counter += 1
        active_mode = current_start_mode
        run_seed = args.seed + (run_counter - 1) * 100
        run = RestaurantRun(seed=run_seed)
        state = run.reset(seed=run_seed)
        env = run.env
        agent.reset()
        rng = np.random.default_rng(run_seed + 10000)

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        pacer = SimulationPacer(mode=active_mode)
        if active_mode != "play":
            pacer.set_speed_multiplier(load_saved_agent_speed())
        else:
            pacer.reset_speed()

        used_human = active_mode == "play"
        used_agent = active_mode != "play"
        clock_out_enabled = load_agent_clock_out()

        print(
            f"[Visual{' Headless' if args.headless else ''}] mode={active_mode} "
            f"seed={run_seed} record={args.record} "
            f"model={'ml.agent.SelfAwareAgent' if using_real_ml else 'ui.fake_model.FakeSelfAwareAgent'}"
        )

        quit_app = False
        next_action = "menu"
        max_days_cap = args.episodes if (args.headless or args.record) else None

        while run.run_active and not quit_app:
            env = run.env
            state = env._get_state()
            agent.reset()
            recorder = SessionRecorder()
            pacer.reset_accumulator()

            paused = False
            quit_confirm_open = False
            day_done = False
            current_macro_iter: Optional[Iterator] = None
            current_macro_action: Optional[int] = None
            next_shot_time: float = 30.0
            toast_msg: Optional[str] = run.get_day_start_toast()
            toast_until: float = time.monotonic() + 3.0

            # Warning state (once per trigger, 2s fade)
            warned_stamina = False
            warned_angry = False
            warned_dirty = False
            warning_text: Optional[str] = None
            warning_until: float = 0.0

            # Optional agent clock-out tracker & diagnostic snapshot
            low_conf_clock_secs = 0.0
            conf_at_low_stamina: Optional[float] = None

            def show_toast(msg: str, secs: float = 2.0) -> None:
                nonlocal toast_msg, toast_until
                toast_msg = msg
                toast_until = time.monotonic() + secs

            def trigger_warning(msg: str) -> None:
                nonlocal warning_text, warning_until
                warning_text = msg
                warning_until = time.monotonic() + 2.0
                if not args.headless:
                    renderer.play_warning_beep()

            hint_action = int(agent.act(state))
            conf_mean, conf_std = agent.confidence(state, hint_action)
            mode_label = str(agent.mode(state))
            explanation = str(agent.explain(state))

            if args.record and run.day == 1:
                renderer.render(
                    env=env,
                    state=state,
                    day_num=run.day,
                    confidence_mean=conf_mean,
                    confidence_std=conf_std,
                    mode_label=mode_label,
                    explanation=explanation,
                    control_mode=active_mode,
                    paused=paused,
                    speed_multiplier=pacer.speed_multiplier,
                    fast_forward=False,
                    toast_message=toast_msg,
                    nearby_prompt=env.get_nearby_prompt(),
                    display_coins=run.run_net,
                    display_rating=run.run_star_rating,
                )
                renderer.save_screenshot(str(shots_dir / f"ep{run.day:02d}_t000.png"))

            while not day_done and run.run_active and not quit_app:
                dt = (1.0 / max(1, args.fps)) if args.headless else (renderer.clock.tick(args.fps) / 1000.0)
                now = time.monotonic()
                if toast_msg is not None and now > toast_until:
                    toast_msg = None

                interact_pressed = False
                stock_drop_pressed = False

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        quit_app = True
                        break

                    if quit_confirm_open:
                        if event.type == pygame.KEYDOWN:
                            if event.key == pygame.K_y:
                                reason = END_REASON_QUIT_AGENT if active_mode != "play" else END_REASON_QUIT_PLAYER
                                run.quit_run(reason)
                                quit_confirm_open = False
                                day_done = True
                                break
                            elif event.key in (pygame.K_n, pygame.K_ESCAPE):
                                quit_confirm_open = False
                        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                            choice = renderer.hit_test_quit_popup(event.pos)
                            if choice == "yes":
                                reason = END_REASON_QUIT_AGENT if active_mode != "play" else END_REASON_QUIT_PLAYER
                                run.quit_run(reason)
                                quit_confirm_open = False
                                day_done = True
                                break
                            elif choice == "no":
                                quit_confirm_open = False
                        continue

                    if event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_ESCAPE, pygame.K_q):
                            quit_confirm_open = True
                        elif event.key == pygame.K_SPACE:
                            paused = not paused
                            show_toast("Paused" if paused else "Resumed", 1.2)
                        elif event.key == pygame.K_TAB:
                            current_macro_iter = None
                            current_macro_action = None
                            if active_mode == "play":
                                active_mode = "agent"
                                used_agent = True
                                pacer.set_mode("agent")
                                show_toast("Handover -> AGENT walking (TAB to take back)")
                            else:
                                active_mode = "play"
                                used_human = True
                                pacer.set_mode("play")
                                show_toast("Handover -> YOU controlling (WASD + E)")
                        elif event.key == pygame.K_LEFTBRACKET:
                            sp = pacer.cycle_speed(-1)
                            if active_mode != "play":
                                save_agent_speed(sp)
                            show_toast(f"Speed: {format_speed_label(sp)}", 1.2)
                        elif event.key == pygame.K_RIGHTBRACKET:
                            sp = pacer.cycle_speed(1)
                            if active_mode != "play":
                                save_agent_speed(sp)
                            show_toast(f"Speed: {format_speed_label(sp)}", 1.2)
                        elif event.key == pygame.K_BACKSLASH:
                            sp = pacer.reset_speed()
                            if active_mode != "play":
                                save_agent_speed(sp)
                            show_toast("Speed reset: 1x", 1.2)
                        elif event.key == pygame.K_r:
                            env.trigger_rush(40)
                            show_toast("RUSH HOUR triggered (40s)!", 1.8)
                        elif event.key == pygame.K_k or (event.key == pygame.K_s and active_mode != "play"):
                            stock_drop_pressed = True
                            env.set_stock(0.1)
                            show_toast("Kitchen stock dropped to 10%!", 1.8)
                        elif event.key == pygame.K_t:
                            env.set_stamina(0.2)
                            show_toast("Waiter stamina dropped to 20%!", 1.8)
                        elif active_mode == "play" and event.key == pygame.K_e:
                            interact_pressed = True
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        if renderer.hit_test_end_run_button(event.pos):
                            quit_confirm_open = True
                        else:
                            sp_delta = renderer.hit_test_speed_button(event.pos)
                            if sp_delta is not None:
                                sp = pacer.cycle_speed(sp_delta)
                                if active_mode != "play":
                                    save_agent_speed(sp)
                                show_toast(f"Speed: {format_speed_label(sp)}", 1.2)
                            elif active_mode == "play":
                                tile = renderer.px_to_tile(event.pos[0], event.pos[1])
                                if tile is not None:
                                    env.set_human_click_goal(tile[0], tile[1])

                if quit_app or not run.run_active or day_done:
                    break

                state = env._get_state()
                keys = pygame.key.get_pressed()
                fast_forward = bool(keys[pygame.K_f]) and (active_mode != "play") and not args.headless

                n_ticks = 0
                if not paused and not quit_confirm_open:
                    if args.headless:
                        n_ticks = 20
                    else:
                        n_ticks = pacer.advance(dt, fast_forward=fast_forward)

                move_dx = 0.0
                move_dy = 0.0
                if active_mode == "play":
                    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                        move_dx -= 1.0
                    if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                        move_dx += 1.0
                    if keys[pygame.K_w] or keys[pygame.K_UP]:
                        move_dy -= 1.0
                    if keys[pygame.K_s] or keys[pygame.K_DOWN]:
                        if not stock_drop_pressed:
                            move_dy += 1.0

                for tick_i in range(n_ticks):
                    if day_done or not run.run_active:
                        break
                    if active_mode == "play":
                        state, r, day_done, info, completed = env.tick_human(
                            move_dx=move_dx,
                            move_dy=move_dy,
                            interact_pressed=(interact_pressed and tick_i == 0),
                        )
                        info = run._enrich_info(info, day_done)
                        if completed is not None:
                            recorder.record_step(
                                state=completed["state"],
                                action=completed["action"],
                                reward=completed["reward"],
                                next_state=state,
                                done=day_done,
                                info=info,
                                source="human",
                            )
                    else:
                        if current_macro_iter is None:
                            current_macro_action = _select_ai_action(active_mode, state, agent, rng)
                            current_macro_iter = run.step_iter(current_macro_action)
                        try:
                            state, r, day_done, info = next(current_macro_iter)
                        except StopIteration:
                            current_macro_iter = None
                            day_done = env._is_done()
                            if not day_done:
                                current_macro_action = _select_ai_action(active_mode, state, agent, rng)
                                current_macro_iter = run.step_iter(current_macro_action)
                                try:
                                    state, r, day_done, info = next(current_macro_iter)
                                except StopIteration:
                                    current_macro_iter = None
                                    day_done = env._is_done()
                            if day_done:
                                run._enrich_info(env._make_info(0, 0, False), True)

                    # Track warnings (once per trigger)
                    if env.stamina < WARN_STAMINA_THRESHOLD:
                        if conf_at_low_stamina is None:
                            eval_a = int(agent.act(state))
                            conf_at_low_stamina = agent.confidence(state, eval_a)[0]
                        if not warned_stamina:
                            warned_stamina = True
                            trigger_warning("Warning: stamina low, go rest")
                    elif env.stamina >= 0.30:
                        warned_stamina = False
                        conf_at_low_stamina = None

                    if env.total_angry == WARN_ANGRY_COUNT:
                        if not warned_angry:
                            warned_angry = True
                            trigger_warning("Warning: 4 angry customers, one more and the restaurant closes")
                    elif env.total_angry < WARN_ANGRY_COUNT:
                        warned_angry = False

                    if env.bin_full or env.cleanliness < WARN_CLEANLINESS_THRESHOLD:
                        if not warned_dirty:
                            warned_dirty = True
                            trigger_warning("Warning: trash can full, restaurant getting dirty")
                    elif not env.bin_full and env.cleanliness >= 0.35:
                        warned_dirty = False

                    # Optional agent clock-out
                    if clock_out_enabled and active_mode != "play" and not day_done:
                        eval_a = current_macro_action if current_macro_action is not None else int(agent.act(state))
                        c_mean, _ = agent.confidence(state, eval_a)
                        if c_mean < 0.25 and env.stamina < 0.20:
                            low_conf_clock_secs += SIM_DT
                            if low_conf_clock_secs >= 30.0:
                                run.quit_run(END_REASON_AGENT_CLOCK_OUT)
                                day_done = True
                                break
                        else:
                            low_conf_clock_secs = 0.0

                    if args.record and env.game_time >= next_shot_time:
                        shot_sec = int(round(env.game_time))
                        eval_a = int(agent.act(state)) if current_macro_action is None else current_macro_action
                        cm, cs = agent.confidence(state, eval_a)
                        renderer.render(
                            env=env,
                            state=state,
                            day_num=run.day,
                            confidence_mean=cm,
                            confidence_std=cs,
                            mode_label=str(agent.mode(state)),
                            explanation=str(agent.explain(state)),
                            control_mode=active_mode,
                            paused=paused,
                            speed_multiplier=pacer.speed_multiplier,
                            fast_forward=fast_forward,
                            toast_message=toast_msg,
                            nearby_prompt=env.get_nearby_prompt(),
                            dt=dt,
                            display_coins=run.run_net,
                            display_rating=run.run_star_rating,
                        )
                        renderer.save_screenshot(str(shots_dir / f"ep{run.day:02d}_t{shot_sec:03d}.png"))
                        next_shot_time += 30.0

                eval_action = (
                    int(agent.act(state))
                    if active_mode == "play" or current_macro_action is None
                    else current_macro_action
                )
                conf_mean, conf_std = agent.confidence(state, eval_action)
                mode_label = str(agent.mode(state))
                explanation = str(agent.explain(state))

                warn_alpha = 0.0
                if warning_text is not None:
                    rem_w = warning_until - time.monotonic()
                    if rem_w > 0.0:
                        warn_alpha = min(1.0, rem_w / 0.6)
                    else:
                        warning_text = None

                renderer.render(
                    env=env,
                    state=state,
                    day_num=run.day,
                    confidence_mean=conf_mean,
                    confidence_std=conf_std,
                    mode_label=mode_label,
                    explanation=explanation,
                    control_mode=active_mode,
                    paused=paused,
                    speed_multiplier=pacer.speed_multiplier,
                    fast_forward=fast_forward,
                    toast_message=toast_msg,
                    nearby_prompt=env.get_nearby_prompt(),
                    dt=dt,
                    display_coins=run.run_net,
                    display_rating=run.run_star_rating,
                    warning_text=warning_text,
                    warning_alpha=warn_alpha,
                    flip=not quit_confirm_open,
                )
                if quit_confirm_open:
                    renderer.render_quit_confirm_overlay(run.day, run.run_net)

            # End of day (or window closed mid-day)
            p_code, p_label = _player_labels(used_human, used_agent, active_mode)
            if quit_app:
                run.quit_run(END_REASON_QUIT_AGENT if active_mode != "play" else END_REASON_QUIT_PLAYER)

            day_entry = run.record_current_day()
            save_day_stats_csv(
                run_id=run_id,
                day=day_entry["day"],
                player=p_code,
                end_reason=day_entry["end_reason"],
                ledger=day_entry["ledger"],
                served=day_entry["served"],
                angry_left=day_entry["angry_left"],
                game_time=day_entry["game_time"],
            )
            saved_npz, n_human = recorder.save_session(
                day_num=run.day,
                mode=active_mode,
                write_stats=False,
            )
            if saved_npz is not None:
                print(f"[Recorder] Saved {n_human} tasks (Day {run.day}) -> {saved_npz}")

            print(
                f"Day {run.day} ended ({day_entry['end_reason']}, {day_entry['game_time']:.1f}s): "
                f"net={day_entry['net']:+d} (earned=+{day_entry['earned']}, lost=-{day_entry['lost']}) | "
                f"served={day_entry['served']} | angry={day_entry['angry_left']} | run_net={run.run_net:+d}"
            )

            if quit_app:
                break

            # Cap headless/record runs if --episodes N was requested
            if max_days_cap is not None and run.day >= max_days_cap:
                if run.end_reason is None:
                    run.end_reason = day_entry["end_reason"]
                    run.end_message = day_entry["end_message"]
                run.run_active = False
                break

            # TIME_UP -> brief "DAY N COMPLETE" overlay (~4s, SPACE to skip) then Day N+1!
            if day_entry["end_reason"] == END_REASON_TIME_UP and run.run_active:
                if not args.headless:
                    wait_end = time.monotonic() + 4.0
                    skip_wait = False
                    while time.monotonic() < wait_end and not skip_wait and not quit_app:
                        for ev in pygame.event.get():
                            if ev.type == pygame.QUIT:
                                quit_app = True
                                break
                            if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_SPACE, pygame.K_RETURN):
                                skip_wait = True
                                break
                        renderer.render(
                            env=env,
                            state=state,
                            day_num=run.day,
                            confidence_mean=conf_mean,
                            confidence_std=conf_std,
                            mode_label=mode_label,
                            explanation=explanation,
                            control_mode=active_mode,
                            paused=True,
                            speed_multiplier=pacer.speed_multiplier,
                            fast_forward=False,
                            display_coins=run.run_net,
                            display_rating=run.run_star_rating,
                            flip=False,
                        )
                        renderer.render_day_complete_overlay(
                            day_num=run.day,
                            day_summary=day_entry,
                            countdown_secs=wait_end - time.monotonic(),
                        )
                        renderer.clock.tick(args.fps)
                if quit_app:
                    break
                run.start_next_day()
                continue

        # Run ended -> save runs.csv & highscores
        p_code, p_label = _player_labels(used_human, used_agent, active_mode)
        totals = run.run_totals
        final_reason = run.end_reason or run.day_history[-1]["end_reason"]
        final_msg = run.end_message or END_MESSAGES.get(final_reason, "Run ended.")

        save_run_stats_csv(
            run_id=run_id,
            player=p_code,
            end_reason=final_reason,
            days_survived=totals["days_survived"],
            run_net=totals["net"],
            earned=totals["earned"],
            lost=totals["lost"],
        )
        is_new_record, _ = update_highscore(totals["days_survived"], totals["net"])

        if quit_app or args.headless:
            return "quit"

        # Show RUN OVER / GAME OVER / DAY COMPLETE overlay until user picks Play again / Watch agent / Main menu
        agg_ledger = run.get_aggregated_ledger()
        final_a = int(agent.act(state))
        final_conf, _ = agent.confidence(state, final_a)
        final_mode = str(agent.mode(state))
        insight = (
            _build_agent_insight(final_reason, conf_at_low_stamina, final_conf, final_mode)
            if "Agent" in p_label
            else None
        )

        scroll_off = 0
        decided: Optional[str] = None
        while decided is None:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    return "quit"
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_r:
                        decided = "play_again"
                    elif ev.key == pygame.K_a:
                        decided = "watch_agent"
                    elif ev.key in (pygame.K_m, pygame.K_ESCAPE):
                        decided = "main_menu"
                    elif ev.key == pygame.K_UP:
                        scroll_off = max(0, scroll_off - 1)
                    elif ev.key == pygame.K_DOWN:
                        scroll_off = min(max(0, len(run.day_history) - 10), scroll_off + 1)
                elif ev.type == pygame.MOUSEWHEEL:
                    scroll_off = max(0, min(max(0, len(run.day_history) - 10), scroll_off - ev.y))
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    btn = renderer.hit_test_result_button(ev.pos)
                    if btn is not None:
                        decided = btn

            renderer.render(
                env=env,
                state=state,
                day_num=run.day,
                confidence_mean=final_conf,
                confidence_std=0.0,
                mode_label=final_mode,
                explanation=explanation,
                control_mode=active_mode,
                paused=True,
                speed_multiplier=pacer.speed_multiplier,
                fast_forward=False,
                display_coins=totals["net"],
                display_rating=totals["star_rating"],
                flip=False,
            )
            renderer.render_run_over_overlay(
                end_reason=final_reason,
                end_message=final_msg,
                player_label=p_label,
                run_totals=totals,
                ledger=agg_ledger,
                day_history=run.day_history,
                is_new_record=is_new_record,
                agent_final_mode=final_mode,
                agent_final_conf=final_conf,
                agent_insight=insight,
                scroll_offset=scroll_off,
            )
            renderer.clock.tick(args.fps)

        if decided == "play_again":
            current_start_mode = "play"
            continue
        if decided == "watch_agent":
            current_start_mode = "agent"
            continue
        next_action = "menu"
        break

    return next_action


def run_menu_loop(
    renderer: Any,
    args: argparse.Namespace,
    agent: Any,
    using_real_ml: bool,
) -> None:
    """Interactive start menu with background 'Train From My Games' thread."""
    import pygame

    training_active = False
    training_progress = 0.0
    training_status = ""
    agent_clock_out = load_agent_clock_out()
    train_avail = training_available()
    lock = threading.Lock()

    def count_sessions() -> int:
        if not HUMAN_DATA_DIR.exists():
            return 0
        return len(list(HUMAN_DATA_DIR.glob("session_*.npz")))

    def start_training_thread() -> None:
        nonlocal training_active, training_progress, training_status, agent, using_real_ml
        with lock:
            if training_active:
                return
            training_active = True
            training_progress = 0.02
            training_status = "Starting offline training from recorded human sessions..."

        def on_progress(frac: float, msg: str) -> None:
            nonlocal training_progress, training_status
            with lock:
                training_progress = frac
                training_status = msg

        def worker() -> None:
            nonlocal training_active, training_progress, training_status, agent, using_real_ml
            try:
                if hasattr(agent, "finetune_from_human"):
                    res = agent.finetune_from_human(
                        epochs=10,
                        rounds=1,
                        eval_episodes=100,
                        progress_callback=on_progress,
                    )
                    with lock:
                        training_progress = 1.0
                        if res.get("ok"):
                            training_status = (
                                f"Training complete ({'KEPT' if res.get('kept') else 'ROLLED BACK'}): "
                                f"{res.get('reason', '')[:64]}"
                            )
                        else:
                            training_status = str(res.get("reason", "No sessions found."))
                else:
                    from ml.learn_from_human import learn_from_human

                    res = learn_from_human(
                        epochs=10,
                        rounds=1,
                        eval_episodes=100,
                        progress_callback=on_progress,
                    )
                    agent, using_real_ml = load_self_aware_agent()
                    with lock:
                        training_progress = 1.0
                        training_status = str(res.get("reason", "Done."))
            except Exception as exc:
                with lock:
                    training_status = f"Training error: {exc}"
            finally:
                with lock:
                    training_active = False

        t = threading.Thread(target=worker, daemon=True)
        t.start()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
                break
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                clicked = renderer.hit_test_menu_button(event.pos)
                with lock:
                    is_training = training_active
                if clicked == "quit":
                    running = False
                    break
                elif clicked == "toggle_clock_out" and not is_training:
                    agent_clock_out = not agent_clock_out
                    save_agent_clock_out(agent_clock_out)
                elif clicked == "train" and not is_training and train_avail:
                    start_training_thread()
                elif clicked in ("play", "agent") and not is_training:
                    outcome = _run_endless_gameplay(
                        renderer=renderer,
                        args=args,
                        start_mode=clicked,
                        agent=agent,
                        using_real_ml=using_real_ml,
                        from_menu=True,
                    )
                    if outcome == "quit":
                        running = False
                        break

        if not running:
            break

        with lock:
            t_active = training_active
            t_prog = training_progress
            t_status = training_status

        renderer.render_menu(
            session_count=count_sessions(),
            training_active=t_active,
            training_progress=t_prog,
            training_status=t_status,
            using_real_ml=using_real_ml,
            agent_clock_out=agent_clock_out,
            training_available=train_avail,
        )
        renderer.clock.tick(args.fps)


def run_visual(args: argparse.Namespace, agent: Any, using_real_ml: bool) -> None:
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    from ui.renderer import RestaurantRenderer

    renderer = RestaurantRenderer(headless=args.headless)
    try:
        if args.mode == "menu" and not args.headless:
            run_menu_loop(renderer, args, agent, using_real_ml)
        else:
            start_mode = "agent" if args.mode == "menu" else args.mode
            outcome = _run_endless_gameplay(
                renderer=renderer,
                args=args,
                start_mode=start_mode,
                agent=agent,
                using_real_ml=using_real_ml,
                from_menu=False,
            )
            if outcome == "menu" and not args.headless:
                run_menu_loop(renderer, args, agent, using_real_ml)
    finally:
        renderer.close()


def run_selftest(agent: Any, using_real_ml: bool) -> int:
    """Headless self-test: run one short day, write to user_data_dir, check no torch."""
    run = RestaurantRun(seed=42)
    state = run.reset(seed=42)
    agent.reset()
    done = False
    while not done:
        act = int(agent.act(state))
        state, _, done, info = run.step(act)

    day_entry = run.record_current_day()
    run.quit_run(day_entry["end_reason"])
    totals = run.run_totals
    save_day_stats_csv(
        run_id="selftest",
        day=1,
        player="agent",
        end_reason=day_entry["end_reason"],
        ledger=day_entry["ledger"],
        served=day_entry["served"],
        angry_left=day_entry["angry_left"],
        game_time=day_entry["game_time"],
    )
    save_run_stats_csv(
        run_id="selftest",
        player="agent",
        end_reason=day_entry["end_reason"],
        days_survived=totals["days_survived"],
        run_net=totals["net"],
        earned=totals["earned"],
        lost=totals["lost"],
    )
    update_highscore(totals["days_survived"], totals["net"])

    torch_loaded = "torch" in sys.modules
    mpl_loaded = "matplotlib" in sys.modules
    log_path = user_data_dir() / "selftest.log"
    log_path.write_text(
        f"OK\n"
        f"frozen={is_frozen()}\n"
        f"using_real_ml={using_real_ml}\n"
        f"torch_loaded={torch_loaded}\n"
        f"matplotlib_loaded={mpl_loaded}\n"
        f"end_reason={day_entry['end_reason']}\n"
        f"net={totals['net']}\n",
        encoding="utf-8",
    )
    if is_frozen() and (torch_loaded or mpl_loaded):
        raise RuntimeError(f"Unexpected heavy import in frozen exe: torch={torch_loaded}, mpl={mpl_loaded}")
    print("OK")
    return 0


def run_selftest_gui(agent: Any, using_real_ml: bool) -> int:
    """Automated ~20s real-window GUI smoke test for standalone exe verification."""
    import pygame
    from ui.renderer import RestaurantRenderer

    _enable_windows_dpi_awareness()
    renderer = RestaurantRenderer(headless=False)
    try:
        # 1. Briefly render Start Menu (verify greyed-out train button doesn't crash)
        renderer.render_menu(
            session_count=0,
            using_real_ml=using_real_ml,
            training_available=training_available(),
        )
        pygame.event.pump()

        # 2. Launch Play mode -> walk & interact -> TAB to Watch Agent at 4x -> finish Day 1 -> Result screen
        run = RestaurantRun(seed=42)
        state = run.reset(seed=42)
        env = run.env
        agent.reset()
        recorder = SessionRecorder()
        pacer = SimulationPacer(mode="play")

        active_mode = "play"
        current_macro_iter: Optional[Iterator] = None
        current_macro_action: Optional[int] = None
        frames_rendered = 0
        t0 = time.monotonic()

        # Play for ~5 real seconds (WASD + E), then TAB to Agent at 4x + F until Day 1 ends or 22s elapsed
        while not env._is_done() and (time.monotonic() - t0) < 24.0:
            dt = renderer.clock.tick(FPS) / 1000.0
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    break

            elapsed_real = time.monotonic() - t0
            if active_mode == "play" and elapsed_real >= 5.0:
                active_mode = "agent"
                pacer.set_mode("agent")
                pacer.set_speed_multiplier(4.0)

            fast_fwd = active_mode == "agent"
            n_ticks = pacer.advance(dt, fast_forward=fast_fwd)

            for tick_i in range(n_ticks):
                if env._is_done():
                    break
                if active_mode == "play":
                    dx = 1.0 if (elapsed_real % 2.0) < 1.0 else -1.0
                    state, r, d, info, completed = env.tick_human(
                        move_dx=dx,
                        move_dy=0.0,
                        interact_pressed=(tick_i == 0 and int(elapsed_real * 2) % 2 == 0),
                    )
                    if completed is not None:
                        recorder.record_step(
                            completed["state"],
                            completed["action"],
                            completed["reward"],
                            state,
                            d,
                            info,
                            source="human",
                        )
                else:
                    if current_macro_iter is None:
                        current_macro_action = int(agent.act(state))
                        current_macro_iter = run.step_iter(current_macro_action)
                    try:
                        state, r, d, info = next(current_macro_iter)
                    except StopIteration:
                        current_macro_iter = None

            eval_a = int(agent.act(state)) if current_macro_action is None else current_macro_action
            cm, cs = agent.confidence(state, eval_a)
            renderer.render(
                env=env,
                state=state,
                day_num=run.day,
                confidence_mean=cm,
                confidence_std=cs,
                mode_label=str(agent.mode(state)),
                explanation=str(agent.explain(state)),
                control_mode=active_mode,
                speed_multiplier=pacer.speed_multiplier,
                fast_forward=fast_fwd,
                dt=dt,
                display_coins=run.run_net,
                display_rating=run.run_star_rating,
            )
            frames_rendered += 1

        # Guarantee minimum 20s duration if Day 1 finished faster
        day_entry = run.record_current_day()
        final_reason = day_entry["end_reason"]
        run.quit_run(final_reason)
        totals = run.run_totals
        save_day_stats_csv(
            run_id="selftest_gui",
            day=1,
            player="mixed",
            end_reason=final_reason,
            ledger=day_entry["ledger"],
            served=day_entry["served"],
            angry_left=day_entry["angry_left"],
            game_time=day_entry["game_time"],
        )
        save_run_stats_csv(
            run_id="selftest_gui",
            player="mixed",
            end_reason=final_reason,
            days_survived=totals["days_survived"],
            run_net=totals["net"],
            earned=totals["earned"],
            lost=totals["lost"],
        )
        recorder.save_session(day_num=1, mode="play", force=True, write_stats=False)
        is_rec, _ = update_highscore(totals["days_survived"], totals["net"])

        # 3. Render Result Screen until >= 20s total real runtime has passed
        agg_ledger = run.get_aggregated_ledger()
        final_conf, _ = agent.confidence(state, int(agent.act(state)))
        final_mode = str(agent.mode(state))
        while (time.monotonic() - t0) < 20.5:
            pygame.event.pump()
            renderer.render(
                env=env,
                state=state,
                day_num=run.day,
                confidence_mean=final_conf,
                confidence_std=0.0,
                mode_label=final_mode,
                explanation=str(agent.explain(state)),
                control_mode=active_mode,
                paused=True,
                display_coins=totals["net"],
                display_rating=totals["star_rating"],
                flip=False,
            )
            renderer.render_run_over_overlay(
                end_reason=final_reason,
                end_message=END_MESSAGES.get(final_reason, "Done"),
                player_label="You + Agent",
                run_totals=totals,
                ledger=agg_ledger,
                day_history=run.day_history,
                is_new_record=is_rec,
                agent_final_mode=final_mode,
                agent_final_conf=final_conf,
                agent_insight="GUI self-test completed.",
            )
            frames_rendered += 1
            renderer.clock.tick(FPS)

        torch_loaded = "torch" in sys.modules
        log_path = user_data_dir() / "selftest_gui.log"
        log_path.write_text(
            f"GUI_OK\n"
            f"frames={frames_rendered}\n"
            f"elapsed_sec={time.monotonic() - t0:.2f}\n"
            f"end_reason={final_reason}\n"
            f"torch_loaded={torch_loaded}\n",
            encoding="utf-8",
        )
        print("GUI_OK")
        return 0
    finally:
        renderer.close()


def _show_crash_popup(crash_path: Path) -> None:
    if os.name == "nt":
        try:
            ctypes.windll.user32.MessageBoxW(
                None,
                f"The game crashed, see crash.log:\n{crash_path}",
                "Self-Aware Waiter - Error",
                0x10,
            )
        except Exception:
            pass


def main() -> None:
    args = parse_args()
    try:
        if args.selftest:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
            agent, using_real_ml = load_self_aware_agent()
            sys.exit(run_selftest(agent, using_real_ml))

        if args.selftest_gui:
            agent, using_real_ml = load_self_aware_agent()
            sys.exit(run_selftest_gui(agent, using_real_ml))

        _enable_windows_dpi_awareness()
        agent, using_real_ml = load_self_aware_agent()
        if args.headless and not args.record:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
            run_headless_only(args, agent, using_real_ml)
        else:
            run_visual(args, agent, using_real_ml)
    except SystemExit:
        raise
    except Exception:
        crash_path = user_data_dir() / "crash.log"
        tb = traceback.format_exc()
        try:
            crash_path.write_text(
                f"[{datetime.now().isoformat()}]\n{tb}\n",
                encoding="utf-8",
            )
        except Exception:
            pass
        print(tb, file=sys.stderr)
        if not args.headless and not args.selftest:
            _show_crash_popup(crash_path)
        sys.exit(1)


if __name__ == "__main__":
    main()

# Self-Aware Waiter

University AI project: a physical top-down restaurant simulation where a waiter agent—powered by **Double-DQN** and a **3-MLP Self-Model Ensemble**—estimates whether it can serve everyone in time, displays calibrated confidence and uncertainty, and adapts its behavior (`NORMAL`, `CAUTIOUS`, `OVERLOADED`) across endless multi-day runs.

---

## Features

- **Physical 24×14 Restaurant & Procedural Human Characters**:
  - Designated stations: **Kitchen Pickup**, **Service Bell** (summons an autonomous blue-shirt helper NPC), **Trash Can** (with fill meter and `FULL` state), **Staff Rest Area** (`REST` sofa + lamp with `Zzz` stamina recovery), **4 tables**, and **Entrance Queue**.
  - Cached A* pathfinding around walls and tables, visible carried items (pizza tray / garbage bag), wiping, serving, and tired-walk animations.
- **Endless Multi-Day Runs (`RestaurantRun`)**:
  - Days run for `180` game seconds (`TIME_UP`) and automatically advance (`Day 1 -> Day 2 -> Day 3 ...`) with overnight resets and capped difficulty scaling (`level = min(day - 1, 12)`).
  - Failure end conditions: `STAMINA_DEPLETED` (collapse at 0 stamina), `TOO_MANY_ANGRY` (5 angry leaves), `DIRTY_SHUTDOWN` (cleanliness `< 0.10` for 20s).
  - Live amber warnings (`stamina < 0.20`, `4 angry`, `bin full / dirty < 0.25`) and an itemized **Coins Ledger** (`Earned`, `Lost`, `NET`, tips, clean bonuses, fines) on the end screen.
- **Human-in-the-Loop Learning (`TAB` handover + Offline Fine-Tuning)**:
  - Play directly with `WASD`/Arrows + `E` (or click to auto-walk), hand control to/from the agent mid-day with `TAB`, and fine-tune the agent from recorded sessions via `ml.learn_from_human` with automatic checkpoint backup & safety rollback.
- **Speed Control (`0.25x`–`4x`)**:
  - Fixed `SIM_DT = 0.05s` simulation decoupled from 30 FPS rendering (`1x` default, up to `2x` in Play mode, up to `4x` + held `F` `8x` fast-forward in Agent mode).

---

## Setup

Python 3.10+ is required.

```bash
pip install -r requirements.txt
pip install -r ml/requirements-ml.txt
```

Run the test suite:

```bash
python -m pytest -v
```

---

## Run Commands

```bash
# Start menu (Play, Watch Agent, Train From My Games, Agent Clock-Out toggle, Quit)
python main.py

# Direct endless Play mode (WASD/Arrows + E, or click to auto-walk)
python main.py --mode play --seed 42

# Direct endless Watch Agent mode
python main.py --mode agent --seed 42

# Fast headless evaluation (no rendering, no waiting)
python main.py --mode agent --episodes 20 --headless
python main.py --mode heuristic --episodes 20 --headless
python main.py --mode random --episodes 20 --headless

# Visual run saving PNG screenshots every 30s into assets/shots/
python main.py --mode agent --episodes 1 --record
```

### Training & Offline Human Learning

```bash
# Retrain DQN + 3-MLP Self-Model Ensemble across difficulty levels 0, 3, 6, 9, 12
python -m ml.run_all

# Offline fine-tuning from recorded human gameplay (with 100-episode safety gate & rollback)
python -m ml.learn_from_human --rounds 1
```

---

## Controls

| Key / Input | Action |
|---|---|
| `W A S D` / `Arrow keys` | Walk (Play mode) |
| `E` | Interact with nearest station/table (`Take order`, `Pick up pizza`, `Deliver`, `Wipe`, `Dump/Empty bin`, `Sit & rest`, `Ring bell`) |
| `Left-click` (floor/station) | Auto-walk to clicked tile using A* (Play mode) |
| `TAB` | Hand over control between **You** and **Agent** mid-day |
| `[` / `]` / `\` | Cycle speed slower / faster / reset to `1x` (or top-bar `-` / `+` buttons) |
| Hold `F` | Temporary `8x` fast-forward (Agent mode only) |
| `SPACE` | Pause / Resume (or skip `DAY N COMPLETE` countdown) |
| `Q` / `ESC` / `End Run` | Open quit confirmation popup (`Y` end run, `N` keep playing) |
| `R` / `K` (Play) or `S` (Agent) / `T` | Demo stress tests: Rush hour (`40s`), Stock `10%`, Stamina `20%` |
| Result screen (`R` / `A` / `M`) | Play again / Watch agent / Main menu (`Up`/`Down` or wheel scrolls per-day table) |

---

## Project Structure

```text
self-aware-waiter/
├── env/
│   ├── constants.py        # End thresholds, ledger coin weights, difficulty ramp, overnight reset
│   ├── grid.py             # 24x14 tile map & cached A* pathfinder
│   ├── restaurant_env.py   # Headless physical RestaurantEnv (step, step_iter, tick_human, ledger)
│   ├── run.py              # Endless multi-day RestaurantRun wrapper
│   ├── heuristic_agent.py  # Rule-based baseline policy
│   └── README.md           # RL reward vs. coins ledger mapping
├── ml/
│   ├── config.py           # Hyperparameters, ENV_IMPORT, thresholds (0.70 / 0.40, std > 0.15)
│   ├── dqn.py              # Double-DQN (9 -> 64 -> 64 -> 5) trainer
│   ├── collect_data.py     # Stress-augmented 20-step safe-horizon data collector
│   ├── selfmodel.py        # 3-MLP ensemble (14 -> 32 -> 32 -> 1) with early stopping
│   ├── agent.py            # SelfAwareAgent API + finetune_from_human / save / rollback
│   ├── evaluate.py         # Single-day & multi-day evaluation + ECE calibration
│   ├── learn_from_human.py # Offline BC + RL fine-tuning with safety rollback
│   ├── run_all.py          # Full pipeline runner -> ml/results.md & ml/plots/*.png
│   ├── checkpoints/        # Trained dqn.pt & selfmodel_0..2.pt
│   ├── plots/              # dqn_reward, selfmodel_loss, comparison, calibration, days_survived
│   ├── results.md          # Latest benchmark results
│   └── tests/test_ml.py    # DummyEnv & SelfAwareAgent API tests
├── ui/
│   ├── renderer.py         # 1000x560 Pygame renderer, human animations, HUD & overlays
│   ├── settings.py         # Fixed-timestep pacer (0.25x-4x) & settings persistence
│   ├── recorder.py         # Session .npz, stats.csv, runs.csv & highscore.json
│   └── fake_model.py       # Fallback agent when ml/ is absent
├── tests/
│   ├── test_env.py         # Contract, determinism, and >=40% heuristic balance tests
│   ├── test_extensions.py  # Pathfinding, speed pacing, recording & rollback tests
│   └── test_end_and_run.py# End reasons, ledger invariants, multi-day run & UI overlay tests
├── main.py                 # Application entry point
├── requirements.txt        # Game dependencies (pygame, numpy, pytest)
├── .gitignore
└── README.md
```

---

## Shared Contract & Latest Results

- **State (`np.float32`, shape `(9,)`, `[0, 1]`)**:
  `[stamina, cleanliness, stock, n_waiting_to_order/4, n_waiting_food/4, n_dirty_tables/4, min_patience, queue_len/6, n_free_tables/4]`
- **Actions**: `0` Take order, `1` Serve, `2` Clean, `3` Rest, `4` Call helper
- **Agent API (`ml/agent.py: SelfAwareAgent`)**: `load(path=None)`, `reset()`, `act(state) -> int`, `confidence(state, action) -> (mean, std)`, `mode(state) -> "Normal" | "Cautious" | "Overloaded"`, `explain(state) -> str`

Latest `python -m ml.run_all` summary (see [ml/results.md](ml/results.md) for full tables):
- **DQN vs Random (100 single-day episodes)**: `+224.7%` improvement (`8.81` vs `-7.07`).
- **Self-Model Ensemble**: Val Accuracy `0.7989`, ROC AUC `0.8628`, `ECE = 0.0328`.
- **Multi-Day `RestaurantRun` Endurance (40 runs each)**:
  - Normal: Self-Aware Agent **`3.50` days** (`575.5` net) vs Plain DQN `0.12` days (`50.4` net).
  - Stress: Self-Aware Agent **`1.52` days** (`210.5` net, `0.00` single-day burnouts) vs Plain DQN `0.03` days (`27.5` net, `0.40` single-day burnouts).

# Self-Aware Waiter — Environment (`env/`)

Headless, deterministic physical restaurant simulation (zero `pygame` imports).

## Files

- `env/constants.py`: End-condition thresholds, itemized coin weights, difficulty ramp parameters, and overnight reset values.
- `env/grid.py`: `24×14` tile grid (`KITCHEN PICKUP`, `BELL`, `TRASH`, `REST`, 4 tables, entrance queue) and cached A* pathfinding.
- `env/restaurant_env.py`: `RestaurantEnv` supporting `step(action)`, `step_iter(action)`, `tick_human(...)`, itemized coin ledger, and `end_reason` reporting.
- `env/run.py`: `RestaurantRun` managing endless multi-day runs (`Day 1 -> Day 2 -> ...`) with overnight resets and difficulty scaling.
- `env/heuristic_agent.py`: Rule-based baseline policy.

---

## RL Reward vs. Itemized Coins Ledger Mapping

The RL reward (`step` / `step_iter`) and the UI coins ledger (`info["ledger"]`) track the exact same physical restaurant events:

| Event | RL Reward | Coins Ledger Item | Notes |
|---|---:|---:|---|
| Customer served | `+10.0` | `+10` (`Served customers`) | Triggered when dish is delivered or served by helper |
| Fast service tip | — | `+0` to `+5` (`Tips`) | `round(5 * normalized_patience)` at delivery |
| Table cleaned & dumped | — | `+2` (`Tables cleaned`) | Awarded when garbage bag is dumped at Trash Can |
| Day completed (`TIME_UP`) | — | `+30 + 5*(day-1)` (`Day-complete bonus`) | Only awarded on `TIME_UP` |
| Angry customer leaves | `-15.0` | `-15` (`Angry leaves`) | Day ends with `TOO_MANY_ANGRY` at 5 angry leaves |
| Stamina hits `0` | `-20.0` | `-20` (`Stamina collapse`) | Day ends with `STAMINA_DEPLETED`, `info["burnout"]=True` |
| Helper called | `-3.0` | `-3` (`Helper called`) | 5s automatic helper, 20s cooldown |
| Trash can overflow | — | `-5` (`Trash overflow`) | Charged each time garbage is added while bin is already full |
| Dirty restaurant fine | — | `-10` (`Dirty fine`) | Charged per 20s of cleanliness `< 0.20` |
| Per-second upkeep | `(-0.02 + 0.05*cleanliness)*dt` | — | Continuous shaping for RL stability |

---

## End Reasons (`info["end_reason"]`)

- `TIME_UP`: `game_time >= 180s` (or `t >= 300` macro-steps).
- `STAMINA_DEPLETED`: Stamina hit `0` (collapse / burnout).
- `TOO_MANY_ANGRY`: `total_angry >= 5` in a single day.
- `DIRTY_SHUTDOWN`: Cleanliness stayed below `0.10` for `20.0` continuous game seconds.

---

## Difficulty Ramp (`env.set_difficulty(level)`)

`level = min(day - 1, 12)` caps at level `12` so late days stay challenging but playable:

- Customer arrival rate: `+6%` per level
- Customer patience: `-2%` per level
- Stamina drain: `+2%` per level
- Garbage per dump: `+3%` per level
- Random rush hours: enabled from Day 3 (`level >= 2`)

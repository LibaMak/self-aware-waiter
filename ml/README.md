# Self-Aware Waiter — ML Module (`ml/`)

Reinforcement learning policy (**DQN**) paired with a **3-MLP self-model ensemble** that predicts whether the waiter can serve everyone in time over the next 20 steps without angry leaves or burnout, and adapts its operating mode (`Normal` / `Cautious` / `Overloaded`) accordingly.

---

## Setup & How to Run

Run all commands from the project root folder (the directory that **contains** `ml/`):

```bash
pip install -r ml/requirements-ml.txt

# Run the complete pipeline: DQN -> Data Collection -> Self-Model -> Evaluation -> Plots & results.md
python -m ml.run_all

# Run unit tests
pytest ml/tests/test_ml.py -v
```

You can also run individual stages:
```bash
python -m ml.dqn
python -m ml.collect_data
python -m ml.selfmodel
python -m ml.evaluate
```

---

## File Overview

| File | Purpose |
|---|---|
| `ml/config.py` | `ENV_IMPORT`, `make_env(seed)` via `importlib`, hyperparameters, thresholds (`0.70` / `0.40`, `std > 0.15`), seeds, paths. |
| `ml/dummy_env.py` | Fast, deterministic standalone `DummyEnv` implementing the shared 9-state / 5-action contract. |
| `ml/dqn.py` | Double-DQN (`9 -> 64 -> 64 -> 5` ReLU), replay buffer, target network, Huber loss, gradient clipping, reward curve plot. |
| `ml/collect_data.py` | Collects `(state, action, label)` with DQN + epsilon-random + stress injections (`label=1` iff no angry leave and no burnout in next 20 steps). |
| `ml/selfmodel.py` | 3-MLP ensemble (`14 -> 32 -> 32 -> 1` sigmoid, BCE, different seeds + bootstrap, early stopping), loss plot, val accuracy & ROC AUC. |
| `ml/agent.py` | `SelfAwareAgent` implementing the shared UI contract (`load`, `reset`, `act`, `confidence`, `mode`, `explain`). |
| `ml/evaluate.py` | 100-episode comparison of Plain DQN vs `SelfAwareAgent` (normal & stress), comparison bar chart, and reliability/calibration diagram (ECE). |
| `ml/run_all.py` | Orchestrates the full pipeline and writes `ml/results.md`. |
| `ml/tests/test_ml.py` | `pytest` contract tests for `DummyEnv` and `SelfAwareAgent`. |

---

## Switching to the Real Game Environment

To train and evaluate against the teammate's `env/restaurant_env.py`:

1. Open `ml/config.py` and change **only one line**:
   ```python
   ENV_IMPORT: str = "env.restaurant_env.RestaurantEnv"
   ```
2. Rerun the full pipeline from the project root:
   ```bash
   python -m ml.run_all
   ```

The UI (`main.py`) automatically loads `ml.agent.SelfAwareAgent` and calls `load(None)` to use the newly trained checkpoints in `ml/checkpoints/`.

---

## Viva Notes (Key Concepts)

### 1. Deep Q-Network (DQN)
- Approximates the action-value function $Q(s, a) \approx \mathbb{E}[\sum_k \gamma^k r_{t+k} \mid s_t=s, a_t=a]$ using a 2-hidden-layer MLP (`9 -> 64 -> 64 -> 5`).
- **Experience Replay** stores transitions `(s, a, r, s', done)` and samples random mini-batches to break temporal correlation.
- **Target Network** (periodically synced) and **Double DQN** target selection stabilize bootstrapped TD targets and reduce Q-value overestimation.
- **Huber Loss (`SmoothL1Loss`)** and **gradient clipping** prevent large TD errors (e.g., from `-20` burnout penalties) from destabilizing updates.

### 2. Self-Model Ensemble (Predictive Self-Awareness)
- Separate from the RL policy, the self-model answers: *"If I take action $a$ in state $s$, will I avoid angry leaves and burnout for the next 20 steps?"*
- It takes the 14-D concatenated vector `[state (9), one_hot(action) (5)]` and predicts $p \in [0, 1]$ via Binary Cross-Entropy.
- We train **3 independent MLPs** (`32 -> 32 -> 1`) with different random seeds and bootstrap resamples.

### 3. Uncertainty via Ensemble Standard Deviation
- The ensemble mean $\mu = \frac{1}{3}\sum_{m=1}^3 p_m(s, a)$ estimates success probability, while the standard deviation $\sigma = \text{std}(p_1, p_2, p_3)$ captures **epistemic uncertainty** (disagreement among models on unfamiliar or borderline states).
- When $\sigma > 0.15$, `SelfAwareAgent.mode(state)` shifts one level more cautious (`Normal -> Cautious`, `Cautious -> Overloaded`), preventing overconfident mistakes in out-of-distribution stress scenarios.

### 4. Calibration & Expected Calibration Error (ECE)
- A model is **well-calibrated** if predictions of 80% confidence actually succeed ~80% of the time.
- **ECE** partitions predictions into $M=10$ equal-width confidence bins and measures the weighted average gap between empirical accuracy and mean confidence:
  $$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left|\text{acc}(B_m) - \text{conf}(B_m)\right|$$
- Lower ECE (closer to `0.0`) means the confidence readout shown to the user (`Can I serve everyone in time? XX%`) is trustworthy, not just accurate at a 0.5 threshold.

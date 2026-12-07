# Self-Aware Waiter — ML Evaluation Results

- **Environment**: `env.restaurant_env.RestaurantEnv` (trained across difficulty levels `0, 3, 6, 9, 12`)
- **Total Pipeline Runtime**: 160.2s (CPU)

## 1. DQN vs Random Baseline (100 Eval Episodes)

| Policy | Avg Reward | Improvement vs Random |
|---|---:|---:|
| Random | -7.07 | — |
| Trained DQN | 8.81 | +224.7% |

## 2. Self-Model Dataset & Ensemble Performance

| Metric | Value |
|---|---:|
| Collected & Balanced Samples | 3682 |
| Raw Positive (Safe-20) Ratio | 0.620 |
| Balanced Positive Ratio | 0.600 |
| Ensemble Validation Accuracy | 0.7989 |
| Ensemble Validation ROC AUC | 0.8628 |
| Mean Ensemble Std (Uncertainty) | 0.0272 |
| Expected Calibration Error (ECE, 10 bins) | 0.0328 |

## 3. Single-Day: Plain DQN vs Self-Aware Agent (100 Episodes Each)

| Scenario | Agent | Avg Reward | Avg Served | Avg Angry Leaves | Avg Burnouts |
|---|---|---:|---:|---:|---:|
| Normal | Plain DQN | 8.81 | 7.89 | 3.31 | 0.42 |
| Normal | Self-Aware Agent | 80.62 | 12.73 | 1.88 | 0.03 |
| Stress (Stamina Drop + Rush) | Plain DQN | -8.71 | 6.28 | 3.24 | 0.40 |
| Stress (Stamina Drop + Rush) | Self-Aware Agent | 43.58 | 11.96 | 3.74 | 0.00 |

## 4. Multi-Day Endless Run Endurance (`RestaurantRun`, up to 12 Days)

| Scenario | Agent | Avg Days Survived | Avg Run Net | End Reason Distribution |
|---|---|---:|---:|---|
| Normal | Plain DQN | 0.12 | 50.4 | DIRTY_SHUTDOWN:1, STAMINA_DEPLETED:22, TOO_MANY_ANGRY:17 |
| Normal | Self-Aware Agent | 3.50 | 575.5 | STAMINA_DEPLETED:10, TOO_MANY_ANGRY:30 |
| Stress | Plain DQN | 0.03 | 27.5 | DIRTY_SHUTDOWN:3, STAMINA_DEPLETED:13, TOO_MANY_ANGRY:24 |
| Stress | Self-Aware Agent | 1.52 | 210.5 | TOO_MANY_ANGRY:40 |

## 5. Generated Plots

- `ml/plots/dqn_reward.png` — DQN training reward curve and 20-episode moving average.
- `ml/plots/selfmodel_loss.png` — Train/validation BCE loss curves for all 3 ensemble MLPs.
- `ml/plots/comparison.png` — Grouped bar chart comparing Plain DQN vs Self-Aware Agent (Normal & Stress).
- `ml/plots/calibration.png` — Reliability diagram and confidence histogram with ECE.
- `ml/plots/days_survived.png` — Multi-day endurance comparison (Avg Days Survived & Avg Run Net).

"""End-to-end ML pipeline: train DQN -> collect data -> train self-model -> evaluate -> results.md."""

from __future__ import annotations

import time
from typing import Any, Dict

from ml.collect_data import collect_dataset
from ml.config import ENV_IMPORT, RESULTS_PATH, ensure_dirs
from ml.dqn import train_dqn
from ml.evaluate import run_evaluation
from ml.selfmodel import train_selfmodel_ensemble


def write_results_markdown(
    dqn_metrics: Dict[str, float],
    data_metrics: Dict[str, float],
    sm_metrics: Dict[str, float],
    eval_results: Dict[str, Any],
    elapsed_sec: float,
) -> None:
    dn = eval_results["dqn_normal"]
    sn = eval_results["selfaware_normal"]
    ds = eval_results["dqn_stress"]
    ss = eval_results["selfaware_stress"]
    ece = float(eval_results["ece"])

    runs = eval_results.get("runs", {})
    rdn = runs.get("dqn_normal", {})
    rsn = runs.get("selfaware_normal", {})
    rds = runs.get("dqn_stress", {})
    rss = runs.get("selfaware_stress", {})

    def _fmt_reasons(d: Dict[str, Any]) -> str:
        rc = d.get("end_reason_counts", {})
        return ", ".join(f"{k}:{v}" for k, v in sorted(rc.items())) if rc else "—"

    content = f"""# Self-Aware Waiter — ML Evaluation Results

- **Environment**: `{ENV_IMPORT}` (trained across difficulty levels `0, 3, 6, 9, 12`)
- **Total Pipeline Runtime**: {elapsed_sec:.1f}s (CPU)

## 1. DQN vs Random Baseline (100 Eval Episodes)

| Policy | Avg Reward | Improvement vs Random |
|---|---:|---:|
| Random | {dqn_metrics['random_avg']:.2f} | — |
| Trained DQN | {dqn_metrics['dqn_avg']:.2f} | {dqn_metrics['gain_pct']:+.1f}% |

## 2. Self-Model Dataset & Ensemble Performance

| Metric | Value |
|---|---:|
| Collected & Balanced Samples | {int(data_metrics['n_samples'])} |
| Raw Positive (Safe-20) Ratio | {data_metrics['raw_pos_rate']:.3f} |
| Balanced Positive Ratio | {data_metrics['balanced_pos_rate']:.3f} |
| Ensemble Validation Accuracy | {sm_metrics['val_acc']:.4f} |
| Ensemble Validation ROC AUC | {sm_metrics['val_auc']:.4f} |
| Mean Ensemble Std (Uncertainty) | {sm_metrics['mean_std']:.4f} |
| Expected Calibration Error (ECE, 10 bins) | {ece:.4f} |

## 3. Single-Day: Plain DQN vs Self-Aware Agent (100 Episodes Each)

| Scenario | Agent | Avg Reward | Avg Served | Avg Angry Leaves | Avg Burnouts |
|---|---|---:|---:|---:|---:|
| Normal | Plain DQN | {dn['avg_reward']:.2f} | {dn['avg_served']:.2f} | {dn['avg_angry']:.2f} | {dn['avg_burnouts']:.2f} |
| Normal | Self-Aware Agent | {sn['avg_reward']:.2f} | {sn['avg_served']:.2f} | {sn['avg_angry']:.2f} | {sn['avg_burnouts']:.2f} |
| Stress (Stamina Drop + Rush) | Plain DQN | {ds['avg_reward']:.2f} | {ds['avg_served']:.2f} | {ds['avg_angry']:.2f} | {ds['avg_burnouts']:.2f} |
| Stress (Stamina Drop + Rush) | Self-Aware Agent | {ss['avg_reward']:.2f} | {ss['avg_served']:.2f} | {ss['avg_angry']:.2f} | {ss['avg_burnouts']:.2f} |

## 4. Multi-Day Endless Run Endurance (`RestaurantRun`, up to 12 Days)

| Scenario | Agent | Avg Days Survived | Avg Run Net | End Reason Distribution |
|---|---|---:|---:|---|
| Normal | Plain DQN | {rdn.get('avg_days_survived', 0.0):.2f} | {rdn.get('avg_run_net', 0.0):.1f} | {_fmt_reasons(rdn)} |
| Normal | Self-Aware Agent | {rsn.get('avg_days_survived', 0.0):.2f} | {rsn.get('avg_run_net', 0.0):.1f} | {_fmt_reasons(rsn)} |
| Stress | Plain DQN | {rds.get('avg_days_survived', 0.0):.2f} | {rds.get('avg_run_net', 0.0):.1f} | {_fmt_reasons(rds)} |
| Stress | Self-Aware Agent | {rss.get('avg_days_survived', 0.0):.2f} | {rss.get('avg_run_net', 0.0):.1f} | {_fmt_reasons(rss)} |

## 5. Generated Plots

- `ml/plots/dqn_reward.png` — DQN training reward curve and 20-episode moving average.
- `ml/plots/selfmodel_loss.png` — Train/validation BCE loss curves for all 3 ensemble MLPs.
- `ml/plots/comparison.png` — Grouped bar chart comparing Plain DQN vs Self-Aware Agent (Normal & Stress).
- `ml/plots/calibration.png` — Reliability diagram and confidence histogram with ECE.
- `ml/plots/days_survived.png` — Multi-day endurance comparison (Avg Days Survived & Avg Run Net).
"""
    RESULTS_PATH.write_text(content, encoding="utf-8")
    print(f"[RunAll] Saved report to {RESULTS_PATH}")


def main() -> None:
    t0 = time.perf_counter()
    ensure_dirs()

    print("=== Step 1/4: Training DQN ===")
    dqn_metrics = train_dqn()

    print("\n=== Step 2/4: Collecting Self-Model Dataset ===")
    data_metrics = collect_dataset()

    print("\n=== Step 3/4: Training 3-MLP Self-Model Ensemble ===")
    sm_metrics = train_selfmodel_ensemble()

    print("\n=== Step 4/4: Evaluating Plain DQN vs Self-Aware Agent ===")
    eval_results = run_evaluation()

    elapsed = time.perf_counter() - t0
    write_results_markdown(dqn_metrics, data_metrics, sm_metrics, eval_results, elapsed)
    print(f"\n=== Pipeline completed in {elapsed:.1f}s ===")


if __name__ == "__main__":
    main()

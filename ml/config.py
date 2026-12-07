"""Central configuration for the Self-Aware Waiter ML pipeline."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Optional

# Connected to the physical RestaurantEnv (switch to "ml.dummy_env.DummyEnv" for standalone ML tests)
ENV_IMPORT: str = "env.restaurant_env.RestaurantEnv"

# Shared environment contract constants
N_STATE: int = 9
N_ACTIONS: int = 5
EPISODE_LEN: int = 300

ACTION_TAKE_ORDER: int = 0
ACTION_SERVE: int = 1
ACTION_CLEAN: int = 2
ACTION_REST: int = 3
ACTION_CALL_HELPER: int = 4

ACTION_NAMES = (
    "Take order",
    "Serve",
    "Clean",
    "Rest",
    "Call helper",
)

# Directories & paths (all inside ml/)
ML_DIR: Path = Path(__file__).resolve().parent
CHECKPOINT_DIR: Path = ML_DIR / "checkpoints"
PLOTS_DIR: Path = ML_DIR / "plots"
DATA_PATH: Path = ML_DIR / "data.npz"
RESULTS_PATH: Path = ML_DIR / "results.md"
DQN_CHECKPOINT: Path = CHECKPOINT_DIR / "dqn.pt"

# Self-awareness mode thresholds
CONF_NORMAL: float = 0.70
CONF_CAUTIOUS: float = 0.40
STD_SHIFT_THRESHOLD: float = 0.15

# Random seeds
GLOBAL_SEED: int = 42
ENSEMBLE_SEEDS = (101, 202, 303)

# DQN hyperparameters (tuned for fast CPU training < 2 min)
DQN_HIDDEN: int = 64
DQN_EPISODES: int = 450
DQN_BATCH_SIZE: int = 128
DQN_BUFFER_SIZE: int = 50_000
DQN_GAMMA: float = 0.97
DQN_LR: float = 1e-3
DQN_REWARD_SCALE: float = 0.1
DQN_EPS_START: float = 1.0
DQN_EPS_END: float = 0.05
DQN_EPS_DECAY_EPISODES: int = 300
DQN_TARGET_UPDATE_STEPS: int = 300
DQN_TRAIN_START: int = 1000
DQN_TRAIN_FREQ: int = 2
DQN_GRAD_CLIP: float = 1.0

# Data collection hyperparameters
COLLECT_EPISODES: int = 180
COLLECT_HORIZON: int = 20
COLLECT_EPS_RANGE = (0.05, 0.35)
COLLECT_STRESS_PROB: float = 0.65

# Self-model ensemble hyperparameters
SELFMODEL_INPUT_DIM: int = N_STATE + N_ACTIONS  # 14
SELFMODEL_HIDDEN: int = 32
SELFMODEL_EPOCHS: int = 45
SELFMODEL_BATCH_SIZE: int = 256
SELFMODEL_LR: float = 2e-3
SELFMODEL_PATIENCE: int = 6
SELFMODEL_VAL_SPLIT: float = 0.20

# Evaluation hyperparameters
EVAL_EPISODES: int = 100
EVAL_BASE_SEED: int = 5000


def make_env(seed: Optional[int] = None) -> Any:
    """Instantiate the configured environment via importlib."""
    module_name, class_name = ENV_IMPORT.rsplit(".", 1)
    module = importlib.import_module(module_name)
    env_cls = getattr(module, class_name)
    return env_cls(seed=seed)


def ensure_dirs() -> None:
    """Create checkpoint and plot directories inside ml/."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

"""Ensemble of 3 MLPs predicting P(no angry_left & no burnout in next 20 steps | s, a)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.config import (
    CHECKPOINT_DIR,
    DATA_PATH,
    ENSEMBLE_SEEDS,
    GLOBAL_SEED,
    N_ACTIONS,
    N_STATE,
    PLOTS_DIR,
    SELFMODEL_BATCH_SIZE,
    SELFMODEL_EPOCHS,
    SELFMODEL_HIDDEN,
    SELFMODEL_INPUT_DIM,
    SELFMODEL_LR,
    SELFMODEL_PATIENCE,
    SELFMODEL_VAL_SPLIT,
    ensure_dirs,
)


class SelfModelMLP(nn.Module):
    """MLP: 14 (state + one-hot action) -> 32 -> 32 -> 1 (sigmoid)."""

    def __init__(
        self,
        input_dim: int = SELFMODEL_INPUT_DIM,
        hidden_dim: int = SELFMODEL_HIDDEN,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def encode_state_action(states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Concatenate state (N, 9) with one-hot action (N, 5) -> (N, 14) float32."""
    states_2d = np.atleast_2d(np.asarray(states, dtype=np.float32))
    acts_1d = np.atleast_1d(np.asarray(actions, dtype=np.int64))
    one_hot = np.zeros((len(acts_1d), N_ACTIONS), dtype=np.float32)
    valid_acts = np.clip(acts_1d, 0, N_ACTIONS - 1)
    one_hot[np.arange(len(acts_1d)), valid_acts] = 1.0
    return np.concatenate([states_2d, one_hot], axis=1)


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC AUC using Mann-Whitney U / rank-sum (no sklearn dependency)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1.0))
    n_neg = int(np.sum(y_true == 0.0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    # Average ranks for ties
    sorted_scores = y_score[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y_true == 1.0]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


class SelfModelEnsemble:
    """Wrapper around 3 trained SelfModelMLP checkpoints."""

    def __init__(self, models: Optional[List[SelfModelMLP]] = None) -> None:
        self.models: List[SelfModelMLP] = models or []

    def load(self, checkpoint_dir: Optional[Path] = None) -> None:
        ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else CHECKPOINT_DIR
        self.models = []
        for idx in range(len(ENSEMBLE_SEEDS)):
            path = ckpt_dir / f"selfmodel_{idx}.pt"
            model = SelfModelMLP()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.eval()
            self.models.append(model)

    @torch.no_grad()
    def confidence(self, state: np.ndarray, action: int) -> Tuple[float, float]:
        """Return (mean, std) probability across the 3-MLP ensemble."""
        if not self.models:
            raise RuntimeError("SelfModelEnsemble not loaded. Call load() first.")
        x_np = encode_state_action(state, np.array([action], dtype=np.int64))
        x_t = torch.from_numpy(x_np)
        preds = [float(m(x_t).item()) for m in self.models]
        mean = float(np.clip(np.mean(preds), 0.0, 1.0))
        std = float(np.clip(np.std(preds), 0.0, 1.0))
        return mean, std

    @torch.no_grad()
    def predict_batch(self, x_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x_t = torch.from_numpy(x_np.astype(np.float32))
        preds = np.stack([m(x_t).numpy() for m in self.models], axis=0)
        return np.mean(preds, axis=0), np.std(preds, axis=0)


def train_selfmodel_ensemble(
    data_path: Optional[Path] = None,
    checkpoint_dir: Optional[Path] = None,
    epochs: int = SELFMODEL_EPOCHS,
) -> Dict[str, float]:
    """Train 3-MLP ensemble with different seeds, early stopping, and save loss plot."""
    ensure_dirs()
    d_path = Path(data_path) if data_path is not None else DATA_PATH
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else CHECKPOINT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    raw = np.load(d_path)
    X = encode_state_action(raw["states"], raw["actions"])
    y = raw["labels"].astype(np.float32)

    # Fixed shuffled train/val split shared across ensemble members for fair ensemble eval
    split_rng = np.random.default_rng(GLOBAL_SEED)
    perm = split_rng.permutation(len(y))
    n_val = int(len(y) * SELFMODEL_VAL_SPLIT)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)

    models: List[SelfModelMLP] = []
    train_curves: List[List[float]] = []
    val_curves: List[List[float]] = []

    criterion = nn.BCELoss()

    for idx, member_seed in enumerate(ENSEMBLE_SEEDS):
        torch.manual_seed(member_seed)
        np.random.seed(member_seed)

        # Bootstrap resample training indices slightly per member for calibrated ensemble diversity
        boot_rng = np.random.default_rng(member_seed)
        boot_idx = boot_rng.integers(0, len(X_train), size=len(X_train))
        ds = TensorDataset(torch.from_numpy(X_train[boot_idx]), torch.from_numpy(y_train[boot_idx]))
        loader = DataLoader(ds, batch_size=SELFMODEL_BATCH_SIZE, shuffle=True)

        model = SelfModelMLP()
        optimizer = torch.optim.Adam(model.parameters(), lr=SELFMODEL_LR)

        best_val_loss = float("inf")
        best_weights = None
        wait = 0
        t_hist: List[float] = []
        v_hist: List[float] = []

        for epoch in range(epochs):
            model.train()
            batch_losses: List[float] = []
            for bx, by in loader:
                pred = model(bx).clamp(1e-6, 1.0 - 1e-6)
                loss = criterion(pred, by)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                batch_losses.append(float(loss.item()))

            model.eval()
            with torch.no_grad():
                v_pred = model(X_val_t).clamp(1e-6, 1.0 - 1e-6)
                v_loss = float(criterion(v_pred, y_val_t).item())

            t_hist.append(float(np.mean(batch_losses)))
            v_hist.append(v_loss)

            if v_loss < best_val_loss - 1e-4:
                best_val_loss = v_loss
                best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= SELFMODEL_PATIENCE:
                    break

        if best_weights is not None:
            model.load_state_dict(best_weights)
        model.eval()
        torch.save(model.state_dict(), ckpt_dir / f"selfmodel_{idx}.pt")
        models.append(model)
        train_curves.append(t_hist)
        val_curves.append(v_hist)

        with torch.no_grad():
            m_preds = model(X_val_t).numpy()
            m_acc = float(np.mean((m_preds >= 0.5) == (y_val >= 0.5)))
            m_auc = compute_roc_auc(y_val, m_preds)
        print(
            f"[SelfModel {idx}] epochs={len(t_hist)} | best_val_bce={best_val_loss:.4f} | "
            f"val_acc={m_acc:.4f} | val_auc={m_auc:.4f}"
        )

    ensemble = SelfModelEnsemble(models)
    ens_mean, ens_std = ensemble.predict_batch(X_val)
    ens_acc = float(np.mean((ens_mean >= 0.5) == (y_val >= 0.5)))
    ens_auc = compute_roc_auc(y_val, ens_mean)
    print(
        f"[SelfModel Ensemble] val_acc={ens_acc:.4f} | val_auc={ens_auc:.4f} | "
        f"mean_std={float(np.mean(ens_std)):.4f}"
    )

    # Save loss curves plot
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ("#2563EB", "#10B981", "#F59E0B")
    for idx, (tc, vc) in enumerate(zip(train_curves, val_curves)):
        ax.plot(tc, linestyle="--", alpha=0.65, color=colors[idx], label=f"M{idx} train")
        ax.plot(vc, linestyle="-", linewidth=2.0, color=colors[idx], label=f"M{idx} val")
    ax.set_title("Self-Model Ensemble BCE Loss (3 MLPs)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary Cross-Entropy Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "selfmodel_loss.png", dpi=140)
    plt.close(fig)

    return {
        "val_acc": ens_acc,
        "val_auc": ens_auc,
        "mean_std": float(np.mean(ens_std)),
    }


if __name__ == "__main__":
    train_selfmodel_ensemble()

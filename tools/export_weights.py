"""Export trained PyTorch DQN and 3-MLP self-model checkpoints to NumPy weights.npz.

Usage:
  python tools/export_weights.py
"""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from ml.config import (
    CHECKPOINT_DIR,
    CONF_CAUTIOUS,
    CONF_NORMAL,
    DQN_CHECKPOINT,
    ENSEMBLE_SEEDS,
    STD_SHIFT_THRESHOLD,
)
from ml.dqn import QNetwork
from ml.selfmodel import SelfModelMLP


def export_weights(
    checkpoint_dir: Path = CHECKPOINT_DIR,
    output_path: Path | None = None,
) -> Path:
    """Export dqn.pt + selfmodel_0..2.pt + thresholds into a single weights.npz file."""
    ckpt_dir = Path(checkpoint_dir)
    out_path = Path(output_path) if output_path is not None else (ckpt_dir / "weights.npz")

    arrays: dict[str, np.ndarray] = {}

    # 1. DQN (Linear -> ReLU -> Linear -> ReLU -> Linear : indices 0, 2, 4)
    dqn = QNetwork()
    dqn.load_state_dict(torch.load(ckpt_dir / DQN_CHECKPOINT.name, map_location="cpu", weights_only=True))
    dqn.eval()
    for layer_idx, net_idx in enumerate((0, 2, 4)):
        layer = dqn.net[net_idx]
        arrays[f"dqn_w{layer_idx}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"dqn_b{layer_idx}"] = layer.bias.detach().cpu().numpy().astype(np.float32)

    # 2. 3-MLP Self-Model ensemble (Linear -> ReLU -> Linear -> ReLU -> Linear -> Sigmoid)
    n_ens = len(ENSEMBLE_SEEDS)
    for m_idx in range(n_ens):
        sm = SelfModelMLP()
        sm.load_state_dict(torch.load(ckpt_dir / f"selfmodel_{m_idx}.pt", map_location="cpu", weights_only=True))
        sm.eval()
        for layer_idx, net_idx in enumerate((0, 2, 4)):
            layer = sm.net[net_idx]
            arrays[f"sm{m_idx}_w{layer_idx}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
            arrays[f"sm{m_idx}_b{layer_idx}"] = layer.bias.detach().cpu().numpy().astype(np.float32)

    # 3. Mode thresholds & metadata
    arrays["n_ensemble"] = np.array(n_ens, dtype=np.int32)
    arrays["conf_normal"] = np.array(CONF_NORMAL, dtype=np.float32)
    arrays["conf_cautious"] = np.array(CONF_CAUTIOUS, dtype=np.float32)
    arrays["std_shift_threshold"] = np.array(STD_SHIFT_THRESHOLD, dtype=np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[ExportWeights] Saved {out_path} ({size_kb:.1f} KB, {n_ens} ensemble members)")
    return out_path


if __name__ == "__main__":
    export_weights()

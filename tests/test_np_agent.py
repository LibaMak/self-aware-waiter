"""Verify NumPy-only SelfAwareAgent matches PyTorch SelfAwareAgent within 1e-4 on 1000 states."""

from __future__ import annotations

import ast
from pathlib import Path
import numpy as np

from ml.agent import SelfAwareAgent as TorchAgent
from ml.np_agent import SelfAwareAgent as NpAgent
from tools.export_weights import export_weights


def test_np_agent_has_no_torch_or_matplotlib_imports() -> None:
    src = Path("ml/np_agent.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("torch", "matplotlib"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("torch", "matplotlib"))


def test_np_agent_matches_torch_agent_1000_states(tmp_path: Path) -> None:
    npz_path = export_weights(output_path=tmp_path / "weights.npz")

    torch_agent = TorchAgent()
    torch_agent.load(None)
    torch_agent.reset()

    np_agent = NpAgent()
    np_agent.load(str(npz_path))
    np_agent.reset()

    rng = np.random.default_rng(12345)
    states = rng.uniform(0.0, 1.0, size=(1000, 9)).astype(np.float32)

    for idx in range(1000):
        s = states[idx]
        act_t = torch_agent.act(s)
        act_n = np_agent.act(s)
        assert act_n == act_t, f"State {idx}: action mismatch {act_n} != {act_t}"

        mean_t, std_t = torch_agent.confidence(s, act_t)
        mean_n, std_n = np_agent.confidence(s, act_n)
        assert abs(mean_n - mean_t) < 1e-4, f"State {idx}: mean diff {abs(mean_n - mean_t)}"
        assert abs(std_n - std_t) < 1e-4, f"State {idx}: std diff {abs(std_n - std_t)}"

        assert np_agent.mode(s) == torch_agent.mode(s)
        assert isinstance(np_agent.explain(s), str)

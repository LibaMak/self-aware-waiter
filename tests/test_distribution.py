"""Tests for distribution build helpers: paths, NumPy agent, and crash logger."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import pytest

import main as app
from utils.paths import resource_path, user_data_dir


def test_resource_path_and_user_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert resource_path("ml/checkpoints/weights.npz").exists()
    monkeypatch.setenv("SELF_AWARE_WAITER_DATA_DIR", str(tmp_path / "app_data"))
    d = user_data_dir()
    assert d.exists() and d.is_dir()
    test_file = d / "probe.txt"
    test_file.write_text("ok", encoding="utf-8")
    assert test_file.read_text(encoding="utf-8") == "ok"


def test_crash_logger_writes_crash_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SELF_AWARE_WAITER_DATA_DIR", str(tmp_path / "crash_data"))
    monkeypatch.setattr(sys, "argv", ["main.py", "--headless"])

    def boom(*_args, **_kwargs):
        raise RuntimeError("Simulated crash for test")

    monkeypatch.setattr(app, "load_self_aware_agent", boom)

    with pytest.raises(SystemExit) as exc:
        app.main()
    assert exc.value.code == 1

    crash_file = tmp_path / "crash_data" / "crash.log"
    assert crash_file.exists()
    content = crash_file.read_text(encoding="utf-8")
    assert "Simulated crash for test" in content

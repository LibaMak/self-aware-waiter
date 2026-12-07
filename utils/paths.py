"""Cross-platform path helpers that work identically in source and PyInstaller exe."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

APP_DIR_NAME = "SelfAwareWaiter"
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller frozen executable."""
    return bool(getattr(sys, "frozen", False))


def resource_path(rel: str | Path) -> Path:
    """Resolve a read-only bundled resource path (uses sys._MEIPASS when frozen)."""
    base = Path(getattr(sys, "_MEIPASS", _PROJECT_ROOT)) if is_frozen() else _PROJECT_ROOT
    return base / Path(rel)


def user_data_dir() -> Path:
    """Return a writable per-user data directory, creating it on demand.

    Windows: %APPDATA%/SelfAwareWaiter (falls back to %TEMP%/SelfAwareWaiter if unwritable).
    Other OS: ~/.selfawarewaiter.
    """
    override = os.environ.get("SELF_AWARE_WAITER_DATA_DIR")
    candidates = []
    if override:
        candidates.append(Path(override))
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
        candidates.append(base / APP_DIR_NAME)
    else:
        candidates.append(Path.home() / ".selfawarewaiter")
    candidates.append(Path(tempfile.gettempdir()) / APP_DIR_NAME)

    for target in candidates:
        try:
            target.mkdir(parents=True, exist_ok=True)
            probe = target / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return target
        except OSError:
            continue
    return candidates[-1]

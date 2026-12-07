"""Self-Aware Waiter ML package (safe for both PyTorch dev and NumPy-only exe)."""

from utils.paths import is_frozen

if is_frozen():
    from ml.np_agent import SelfAwareAgent
else:
    try:
        from ml.agent import SelfAwareAgent
    except ImportError:
        from ml.np_agent import SelfAwareAgent

from ml.config import ENV_IMPORT, make_env

__all__ = ["SelfAwareAgent", "ENV_IMPORT", "make_env"]

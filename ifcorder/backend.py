"""Selection of the compiled acceleration backend.

The pure Python implementation is the reference; the Rust extension is an
optional accelerator.  Set the environment variable IFCORDER_BACKEND to
``python`` to force the pure Python path (useful for differential tests),
``rust`` to require the extension, or leave it at the default ``auto`` to
use the extension whenever it can be imported.
"""

import os

__all__ = ["core", "enabled"]

_MODE = os.environ.get("IFCORDER_BACKEND", "auto").strip().lower()


def _load():
    if _MODE in ("python", "py", "off", "none", "0"):
        return None
    try:
        from . import _core
    except Exception:
        if _MODE in ("rust", "rs", "on", "1"):
            raise
        return None
    return _core


_CORE = _load()


def core():
    """Return the compiled extension module, or None for pure Python."""
    return _CORE


def enabled():
    return _CORE is not None

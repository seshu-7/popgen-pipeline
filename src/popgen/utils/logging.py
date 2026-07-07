"""Minimal, consistent logging configuration for the pipeline.

A single ``get_logger`` factory keeps log format identical across every stage so
that runs are easy to compare line-for-line (which matters for reproducibility).
"""

from __future__ import annotations

import logging
import os

_CONFIGURED = False
_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    level_name = os.environ.get("POPGEN_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT, datefmt="%Y-%m-%dT%H:%M:%S"))
    root = logging.getLogger("popgen")
    root.setLevel(level)
    # Avoid duplicate handlers if configured more than once (e.g. in tests).
    if not root.handlers:
        root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger under the ``popgen`` root logger.

    Parameters
    ----------
    name:
        Dotted suffix, typically ``__name__`` of the calling module.
    """
    _configure_root()
    if not name.startswith("popgen"):
        name = f"popgen.{name}"
    return logging.getLogger(name)

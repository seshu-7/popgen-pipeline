"""Shared utilities: logging, deterministic seeding, and path handling."""

from __future__ import annotations

from popgen.utils.logging import get_logger
from popgen.utils.paths import ensure_dir, resolve_path
from popgen.utils.seeding import set_global_seed

__all__ = ["ensure_dir", "get_logger", "resolve_path", "set_global_seed"]

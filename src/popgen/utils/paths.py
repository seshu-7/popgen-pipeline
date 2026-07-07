"""Path resolution helpers.

All paths in config are interpreted relative to a *project root* (the directory
containing ``config/``), never relative to the current working directory. This
keeps runs reproducible regardless of where the command is invoked from.
"""

from __future__ import annotations

from pathlib import Path


def resolve_path(path: str | Path, root: Path) -> Path:
    """Resolve ``path`` against ``root`` unless it is already absolute."""
    p = Path(path)
    return p if p.is_absolute() else (root / p)


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if needed and return it as a ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

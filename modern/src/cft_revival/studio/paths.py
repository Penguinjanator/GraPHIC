"""Locate read-only Studio helpers and user-writable data independently."""

from __future__ import annotations

import os
from pathlib import Path

_SUPPORT = Path(__file__).resolve().parents[1] / "_studio_support"


def repo_root() -> Path:
    """Source checkout or Vertex bundle, otherwise the wheel's private support tree."""
    if (_SUPPORT / "MDO").is_dir():
        return _SUPPORT
    source = _SUPPORT.parent.parent
    if source.name == "src" and source.parent.name == "modern":
        return source.parent.parent
    return _SUPPORT


def is_wheel(repo: Path) -> bool:
    return repo == _SUPPORT


def output_root(repo: Path) -> Path:
    """Prefer GRAPHIC_HOME. Never write into site-packages by default."""
    home = os.environ.get("GRAPHIC_HOME")
    if home:
        return Path(home).expanduser().resolve()
    return Path.home() / ".graphic" if is_wheel(repo) else repo / "out"

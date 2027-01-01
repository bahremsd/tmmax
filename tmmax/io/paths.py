"""Locations and names of material libraries (standard library only)."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

__all__ = ["RII_PREFIX", "check_name", "library_npy", "user_cache_dir", "user_data_dir"]

RII_PREFIX = "ref.info-"
_NAME = re.compile(r"[A-Za-z0-9_.+-]{1,64}")


def check_name(name: str) -> str:
    """Return ``name`` or raise ``ValueError``: letters, digits and ``_ . + -`` only, no path parts."""
    if not isinstance(name, str) or not _NAME.fullmatch(name) or set(name) == {"."} or name.startswith(RII_PREFIX):
        raise ValueError(
            f"invalid material name {name!r}: use 1 to 64 letters, digits or '_.+-', no path separators, and do not start with {RII_PREFIX!r}"
        )
    return name


def _base(env: str, windows: str, mac: str, unix: str) -> Path:
    if os.environ.get(env):
        return Path(os.environ[env]).expanduser()
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "tmmax" / windows
    if sys.platform == "darwin":
        return Path.home() / "Library" / mac / "tmmax"
    return Path.home() / unix / "tmmax"


def user_data_dir() -> Path:
    """Folder of the user's own materials: ``$TMMAX_DATA_DIR`` or the per-user data folder. Not created."""
    return _base("TMMAX_DATA_DIR", "data", "Application Support", ".local/share")


def user_cache_dir() -> Path:
    """Folder for downloads that can be fetched again: ``$TMMAX_CACHE_DIR`` or the per-user cache folder."""
    return _base("TMMAX_CACHE_DIR", "cache", "Caches", ".cache")


def library_npy(root, name: str) -> Path:
    """Path of one material table below a library root (built-in, user or lab library)."""
    return Path(root) / "numpy" / f"{name}.npy"

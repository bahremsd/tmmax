"""Deprecation helpers used by tmmax.

This module imports only the standard library and sits below the rest of the package.
"""

import importlib
import warnings
from dataclasses import dataclass
from typing import Callable, Tuple


@dataclass(frozen=True)
class Deprecation:
    """A planned removal: ``old`` is replaced by ``new``."""

    old: str
    new: str
    since: str
    remove_in: str


REGISTER: Tuple[Deprecation, ...] = ()


def _parse_version(version: str) -> Tuple[int, int, int]:
    parts = version.split(".")
    if len(parts) != 3:
        raise ValueError(f"version must have the form 'X.Y.Z', got {version!r}")
    try:
        major, minor, patch = (int(part) for part in parts)
    except ValueError:
        raise ValueError(f"version must have the form 'X.Y.Z', got {version!r}") from None
    return major, minor, patch


def _check_removal_window(since: str, remove_in: str) -> None:
    since_major, since_minor, _ = _parse_version(since)
    remove_major, remove_minor, _ = _parse_version(remove_in)
    if remove_major < since_major:
        raise ValueError(f"remove_in ({remove_in}) must not be earlier than since ({since})")
    if remove_major == since_major and remove_minor < since_minor + 2:
        raise ValueError(f"remove_in ({remove_in}) must be at least two minor versions after since ({since})")


def _resolve(path: str) -> Callable:
    module_name, separator, attribute = path.rpartition(".")
    if not separator or not module_name or not attribute:
        raise ValueError(f"expected a dotted path, got {path!r}")
    module = importlib.import_module(module_name)
    return getattr(module, attribute)


def deprecated_alias(old: str, new: str, since: str, *, remove_in: str) -> Callable:
    """Return a wrapper named ``old`` that warns, then calls the callable at ``new``.

    The target at the dotted path ``new`` is imported on the first call, not when the
    alias is created.
    """
    _check_removal_window(since, remove_in)
    message = f"{old} is deprecated since {since} and will be removed in {remove_in}; use {new}"

    def wrapper(*args, **kwargs):
        warnings.warn(message, DeprecationWarning, stacklevel=2)
        return _resolve(new)(*args, **kwargs)

    wrapper.__name__ = old
    wrapper.__qualname__ = old
    wrapper.__doc__ = (
        f"Deprecated alias for ``{new}``.\n\n.. deprecated:: {since}\n   Use ``{new}`` instead. ``{old}`` will be removed in {remove_in}.\n"
    )
    return wrapper

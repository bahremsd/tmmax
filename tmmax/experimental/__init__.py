"""Tested features without a stability promise.

Names and signatures below ``tmmax.experimental`` may change in any minor release.
A feature moves to a stable path after at least one minor release with real users
and golden tests.
"""

import importlib

__all__ = ["active", "aniso", "color", "emission", "manufacturing", "materials_choice", "modes", "pulse", "thermal", "xrr"]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

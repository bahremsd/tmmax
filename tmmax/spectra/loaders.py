"""Cached loaders of the packaged tables (host NumPy, read on first use)."""

from __future__ import annotations

import functools
from importlib import resources

import numpy as np

from .types import SourceSpectrum

__all__ = ["am15d", "am15g", "g173_extraterrestrial", "load_table"]


@functools.lru_cache(maxsize=None)
def load_table(name: str) -> np.ndarray:
    """A packaged ``.npy`` table of ``tmmax/spectra/data``; read-only and cached."""
    with resources.as_file(resources.files("tmmax.spectra") / "data" / f"{name}.npy") as path:
        table = np.load(path)
    table.setflags(write=False)
    return table


def _g173(column: int) -> SourceSpectrum:
    table = load_table("astm_g173_03")
    return SourceSpectrum(table[:, 0] * 1e-9, table[:, column] * 1e9)  # type: ignore[arg-type]


def am15g() -> SourceSpectrum:
    """AM1.5 global on a 37 degree tilt, ASTM G173-03, 1000.4 W/m^2: the reference for flat solar cells."""
    return _g173(2)


def am15d() -> SourceSpectrum:
    """AM1.5 direct plus circumsolar, ASTM G173-03, 900.1 W/m^2: the reference for concentrator cells."""
    return _g173(3)


def g173_extraterrestrial() -> SourceSpectrum:
    """Extraterrestrial column of ASTM G173-03. It stops at 4000 nm (1347.9 W/m^2), so it is not ASTM E490 AM0."""
    return _g173(1)

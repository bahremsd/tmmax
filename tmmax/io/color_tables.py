"""Readers of the packaged CIE tables (host side, cached, read-only)."""

from __future__ import annotations

import functools
import importlib.resources
import json
from dataclasses import dataclass
from functools import partial

import jax
import numpy as np

from .. import units

__all__ = [
    "SpectralTable",
    "available_tables",
    "load_daylight_basis",
    "load_illuminant",
    "load_luminous_efficiency",
    "load_observer",
    "load_test_colours",
    "table_provenance",
]


@partial(jax.tree_util.register_dataclass, data_fields=["wavelength", "values"], meta_fields=["name", "kind"])
@dataclass(frozen=True, eq=False)
class SpectralTable:
    """A named spectrum: ``wavelength (K,)`` in metres and ``values (K,)`` or ``(K, C)``."""

    name: str
    kind: str
    wavelength: np.ndarray
    values: np.ndarray


_OBSERVERS = {
    "CIE1931_2": "cie_1931_2deg_cmf_1nm",
    "CIE1964_10": "cie_1964_10deg_cmf_1nm",
    "CIE2015_2": "cie_2015_2deg_cmf_1nm",
}
_ILLUMINANTS = {
    **{n: ("cie_illuminants_5nm", i) for i, n in enumerate(("A", "C", "D50", "D55", "D65", "D75"), 1)},
    **{f"FL{i}": ("cie_fluorescent_5nm", i) for i in range(1, 13)},
    "E": None,
}
_EFFICIENCY = ("photopic", "scotopic")


@functools.lru_cache(maxsize=None)
def _read(name):
    source = importlib.resources.files("tmmax").joinpath("color", "data", f"{name}.csv")
    with source.open("r", encoding="utf-8") as f:
        table = np.loadtxt(f, delimiter=",", skiprows=1)
    table[:, 0] *= units.nm
    table.setflags(write=False)
    return table


def _known(name, table, what):
    if name not in table:
        raise KeyError(f"unknown {what} {name!r}; choose from {list(table)}")
    return name


@functools.lru_cache(maxsize=None)
def load_observer(name: str = "CIE1931_2") -> SpectralTable:
    """Colour-matching functions ``(K, 3)``: ``"CIE1931_2"``, ``"CIE1964_10"`` or ``"CIE2015_2"``."""
    t = _read(_OBSERVERS[_known(name, _OBSERVERS, "observer")])
    return SpectralTable(name, "observer", t[:, 0], t[:, 1:])


@functools.lru_cache(maxsize=None)
def load_illuminant(name: str = "D65") -> SpectralTable:
    """Relative spectrum of a CIE illuminant: A, C, D50, D55, D65, D75, E or FL1 to FL12."""
    if _ILLUMINANTS[_known(name, _ILLUMINANTS, "illuminant")] is None:
        wl = np.array([300e-9, 830e-9])
        values = np.full(2, 100.0)
        wl.setflags(write=False)
        values.setflags(write=False)
        return SpectralTable(name, "illuminant", wl, values)
    file, column = _ILLUMINANTS[name]  # type: ignore[misc]
    t = _read(file)
    return SpectralTable(name, "illuminant", t[:, 0], t[:, column])


@functools.lru_cache(maxsize=None)
def load_luminous_efficiency(name: str = "photopic") -> SpectralTable:
    """``"photopic"`` (equal to the y function of the 1931 observer) or ``"scotopic"`` (night vision)."""
    _known(name, _EFFICIENCY, "luminous efficiency")
    t = _read("cie_1931_2deg_cmf_1nm" if name == "photopic" else "cie_scotopic_1nm")
    return SpectralTable(name, "luminous_efficiency", t[:, 0], t[:, 2 if name == "photopic" else 1])


@functools.lru_cache(maxsize=None)
def load_daylight_basis() -> SpectralTable:
    """``S0, S1, S2 (K, 3)`` of the CIE daylight illuminants."""
    t = _read("cie_daylight_basis_5nm")
    return SpectralTable("daylight", "basis", t[:, 0], t[:, 1:])


@functools.lru_cache(maxsize=None)
def load_test_colours() -> SpectralTable:
    """Reflectance of the 14 CIE 13.3 test colours, ``(K, 14)``."""
    t = _read("cie_test_colours_5nm")
    return SpectralTable("TCS1-14", "test_colours", t[:, 0], t[:, 1:])


def available_tables() -> dict[str, tuple[str, ...]]:
    """Names accepted by the loaders."""
    return {"observer": tuple(_OBSERVERS), "illuminant": tuple(_ILLUMINANTS), "luminous_efficiency": _EFFICIENCY}


def table_provenance(name: str | None = None) -> dict:
    """Origin of one packaged file, or of all of them."""
    source = importlib.resources.files("tmmax").joinpath("color", "data", "provenance.json")
    entries = json.loads(source.read_text(encoding="utf-8"))
    return entries if name is None else entries[_known(name, entries, "table")]

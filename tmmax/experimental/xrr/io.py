"""Reflectivity files and SLD from a chemical formula (host side)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

__all__ = ["XrrData", "read_reflectivity", "sld_from_formula"]


class XrrData(NamedTuple):
    """Measured curve: ``q`` in 1/angstrom, reflectivity, its standard deviation and the resolution (or ``None``)."""

    q: Any
    y: Any
    sigma: Any
    dq: Any = None


def read_reflectivity(path, *, q_unit: str = "1/A", delimiter: str | None = None) -> XrrData:
    """Read 2 to 4 columns ``q, R, dR, dq``. Comments start with ``#``; other header lines are skipped. Without ``dR`` 5 % of ``R`` is assumed."""
    if q_unit not in ("1/A", "1/nm"):
        raise ValueError(f"q_unit must be '1/A' or '1/nm', got {q_unit!r}")
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        text = line.split("#", 1)[0].replace(",", " ") if delimiter is None else line.split("#", 1)[0]
        try:
            numbers = [float(x) for x in text.split(delimiter) if x.strip()]
        except ValueError:
            continue
        if len(numbers) >= 2:
            rows.append(numbers[:4])
    if not rows or len({len(r) for r in rows}) != 1:
        raise ValueError(f"{path}: expected 2 to 4 columns of numbers")
    table = np.array(rows, float).T
    table = table[:, np.argsort(table[0], kind="stable")]
    scale = 1.0 if q_unit == "1/A" else 0.1
    sigma = table[2] if len(table) > 2 else 0.05 * table[1]
    return XrrData(table[0] * scale, table[1], np.maximum(sigma, 1e-300), table[3] * scale if len(table) > 3 else None)


def sld_from_formula(formula: str, density: float, *, wavelength: float | None = None) -> complex:
    """SLD in 1/angstrom^2 from tables of the package ``periodictable``: X-rays if a ``wavelength`` in angstrom is given, else neutrons."""
    try:
        import periodictable
    except ImportError as error:
        raise ImportError("sld_from_formula needs the package periodictable (pip install periodictable)") from error
    if wavelength is not None:
        re, im = periodictable.xray_sld(formula, density=density, wavelength=wavelength)
    else:
        re, im = periodictable.neutron_sld(formula, density=density, wavelength=1.798)[:2]
    return complex(re, abs(im)) * 1e-6

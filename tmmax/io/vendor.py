"""Text exports of two ellipsometer programs.

Written from descriptions of the formats, not from vendor documents or other readers, and tested with synthetic files only. Check the first
file from your own instrument against the values that the vendor program shows, Delta above all.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .. import units
from .measurements import Measurement, make_measurement

__all__ = ["parse_horiba", "parse_woollam", "read_ellipsometer"]

_CONVENTIONS = ("standard", "byrnes", "folded")


def _to_metres(values, unit):
    table = {
        "nm": lambda x: x * 1e-9,
        "um": lambda x: x * 1e-6,
        "µm": lambda x: x * 1e-6,
        "a": lambda x: x * 1e-10,
        "ev": lambda x: units.HC_EV_M / x,
    }
    if unit.lower() not in table:
        raise ValueError(f"unknown wavelength unit {unit!r}")
    return table[unit.lower()](values)


def _measurement(rows, unit, vendor, delta_convention, sigma):
    """``rows``: wavelength, angle, psi, delta[, sigma_psi, sigma_delta] in the units of the file and degrees."""
    convention = delta_convention or "standard"
    if convention not in _CONVENTIONS:
        raise ValueError(f"delta_convention must be one of {_CONVENTIONS}, got {convention!r}")
    if not rows:
        raise ValueError(f"no data rows found in this {vendor} file")
    table = np.asarray(rows, float)
    psi, delta = np.deg2rad(table[:, 2]), np.deg2rad(table[:, 3])
    if convention == "byrnes":
        delta = np.pi - delta
    if convention != "folded":
        delta = np.mod(delta, 2 * np.pi)
    if table.shape[1] >= 6:
        err = np.deg2rad(table[:, 4:6]).T
    elif sigma is not None:
        err = np.broadcast_to(np.asarray(sigma, float).reshape(-1, 1), (2, len(table)))
    else:
        raise ValueError("the file has no error columns; pass sigma=(sigma_psi, sigma_delta) in radians")
    return make_measurement(
        _to_metres(table[:, 0], unit),
        np.deg2rad(table[:, 1]),
        np.stack([psi, delta]),
        err,
        quantity="psi_delta",
        meta=(("vendor", vendor), ("delta_convention", convention)),
    )


def _numbers(cells):
    try:
        return [float(c) for c in cells]
    except ValueError:
        return None


def parse_woollam(text: str, *, delta_convention: str | None = None, sigma=None) -> Measurement:
    """Rows ``wavelength angle psi delta [sigma_psi sigma_delta]``, with or without a leading ``E``, after a unit line."""
    unit, rows = "nm", []
    for line in text.lstrip("\ufeff").splitlines():
        cells = line.split()
        if len(cells) == 1 and cells[0].lower() in ("nm", "ev", "um", "µm", "a"):
            unit = cells[0]
        elif cells and cells[0] == "E" and len(cells) >= 5:
            rows.append(_numbers(cells[1:7]))
        elif len(cells) >= 4 and _numbers(cells[:4]) is not None:
            rows.append(_numbers(cells[:6]))
    return _measurement([r for r in rows if r is not None], unit, "woollam", delta_convention, sigma)


def parse_horiba(text: str, *, delta_convention: str | None = None, sigma=None) -> Measurement:
    """A ``# INCIDENCE ANGLE`` entry and a ``# DATA`` block with columns ``nm Psi Delta``."""
    angle, unit, rows, key = None, "nm", [], ""
    for line in text.lstrip("\ufeff").splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            key = stripped.lstrip("# ").upper()
            stripped = re.sub(r"^#\s*INCIDENCE ANGLE\s*[:=]?", "", stripped, flags=re.IGNORECASE)
        if key.startswith("INCIDENCE ANGLE") and angle is None:
            found = re.search(r"[-+]?\d+(\.\d+)?", stripped)
            angle = float(found[0]) if found else None
        elif key.startswith("DATA"):
            cells = stripped.split()
            values = _numbers(cells[:3]) if len(cells) >= 3 else None
            if values is None and cells and cells[0].lower() in ("nm", "ev", "um"):
                unit = cells[0]
            elif values is not None:
                rows.append(values)
    if angle is None:
        raise ValueError("no '# INCIDENCE ANGLE' entry found")
    return _measurement([[w, angle, p, d] for w, p, d in rows], unit, "horiba", delta_convention, sigma)


_PARSERS = {"woollam": parse_woollam, "horiba": parse_horiba}


def read_ellipsometer(path, *, format: str | None = None, encoding="utf-8-sig", **kw) -> Measurement:
    """Read an export of WVASE or CompleteEASE (``"woollam"``) or a ``.spe`` file (``"horiba"``).

    ``format=None`` decides from the text. ``delta_convention`` is ``"standard"``, ``"byrnes"`` or ``"folded"`` (0 to 180 degrees, sign
    unknown); ``sigma`` gives the errors when the file has none.
    """
    text = Path(path).read_text(encoding=encoding)
    if format is None:
        if re.search(r"^#\s*DATA", text, flags=re.MULTILINE):
            format = "horiba"
        elif re.search(r"^(E\s+)?[\d.eE+-]+\s+[\d.]+\s+[-\d.]+\s+[-\d.]+", text, flags=re.MULTILINE):
            format = "woollam"
    if format not in _PARSERS:
        raise ValueError(f"unknown format; pass format= one of {sorted(_PARSERS)}. The file starts with: {text[:120]!r}")
    return _PARSERS[format](text, **kw)

"""Wavelength-range checks at the edge (MAT-03).

This module is deliberately small and host-side: NumPy and the standard library
only.  It never imports JAX, pandas, matplotlib, ``os`` or network code, and it
keeps no "already warned" state (Python's warning filter does that job).

``check_range`` is the shared helper for ``tmm()`` here and for the new API
(``tabulate``/``spectrum``) later.  ``common_wavelength_range`` reports the
wavelength interval that several materials have in common, in the caller's unit.
"""

from __future__ import annotations

import warnings

import numpy as np

__all__ = ["check_range", "common_wavelength_range"]

__all__ = ["check_range", "common_wavelength_range"]

_POLICIES = (None, "clamp", "error", "nan")


def _format_um(value_m: float) -> str:
    """Format a wavelength in micrometres with at most 4 significant digits."""
    return f"{float(value_m) * 1e6:.4g}"


def _range_text(lo_m: float, hi_m: float) -> str:
    """``'2-20 um'`` for Si, ``'0.02997-1.511 um'`` for SiO2."""
    return f"{_format_um(lo_m)}-{_format_um(hi_m)} um"


def _warning_text(name: str, lo_m: float, hi_m: float) -> str:
    """The default-policy message; it never contains a requested wavelength."""
    return (
        f"Wavelength outside the data range of '{name}' ({_range_text(lo_m, hi_m)}): "
        "values are clamped to the table end. Pass out_of_range='clamp' to silence, "
        "'error' or 'nan' to be strict."
    )


def _error_text(name: str, lo_m: float, hi_m: float, wavelengths_m: np.ndarray) -> str:
    """The strict-policy message with the offending interval in m and um."""
    low = float(np.min(wavelengths_m))
    high = float(np.max(wavelengths_m))
    return (
        f"Wavelength outside the data range of '{name}' ({_range_text(lo_m, hi_m)}): "
        f"requested {low:.6g} m to {high:.6g} m "
        f"({_format_um(low)} um to {_format_um(high)} um). "
        "Pass out_of_range='clamp' to accept the table end, or choose wavelengths "
        "inside the range."
    )


def check_range(names, table_ranges_m, wavelength_m, *, policy):
    """Return a ``(n_wl,)`` boolean mask: True where a wavelength is outside a table.

    Parameters
    ----------
    names:
        Material names, in the same order as ``table_ranges_m``.
    table_ranges_m:
        One ``(lo, hi)`` pair per material, in metres.  A wavelength exactly at
        ``lo`` or ``hi`` is inside the range.
    wavelength_m:
        Concrete wavelengths in metres, one-dimensional.
    policy:
        ``None`` (clamp, warn once per call site), ``"clamp"`` (silent),
        ``"error"`` (raise :class:`ValueError` before the solver runs) or
        ``"nan"`` (the caller masks those wavelength columns).

    The warning depends only on the material name and its table range, never on
    the requested wavelengths, so Python's default filter shows it once per
    calling line.  Warnings point at the caller's line (``stacklevel=3``:
    ``warnings.warn`` -> this function -> ``tmm`` -> the user).
    """
    if policy not in _POLICIES:
        raise ValueError(f"out_of_range must be None, 'clamp', 'error' or 'nan', not {policy!r}")

    names = list(names)
    ranges = np.asarray(table_ranges_m, dtype=float)
    if ranges.ndim != 2 or ranges.shape[1] != 2:
        raise ValueError("table_ranges_m must contain one (lo, hi) pair per material")
    wavelengths = np.asarray(wavelength_m, dtype=float).reshape(-1)

    outside = np.zeros(wavelengths.shape, dtype=bool)
    for index, name in enumerate(names):
        lo_m, hi_m = float(ranges[index, 0]), float(ranges[index, 1])
        bad = (wavelengths < lo_m) | (wavelengths > hi_m)
        outside |= bad
        if not np.any(bad):
            continue
        if policy is None:
            warnings.warn(_warning_text(name, lo_m, hi_m), UserWarning, stacklevel=3)
        elif policy == "error":
            raise ValueError(_error_text(name, lo_m, hi_m, wavelengths[bad]))
    return outside


def _unit_factor(unit: str) -> float:
    """Factor from micrometres (the database unit) to ``unit``."""
    if unit == "m":
        return 1e-6
    if unit == "um":
        return 1.0
    if unit == "nm":
        return 1e3
    raise ValueError(f"unit must be 'm', 'um' or 'nm', not {unit!r}")


def _table_range_um(name: str) -> tuple[float, float]:
    """Read one table's first/last wavelength (um) with the database loader.

    ``common_wavelength_band`` reads the same CSV through ``load_nk_data_csv``;
    the import sits inside the function so importing this module stays JAX-free.
    """
    from ..data import load_nk_data_csv

    table = np.asarray(load_nk_data_csv(name))
    wavelengths = table[:, 0]
    return float(np.min(wavelengths)), float(np.max(wavelengths))


def common_wavelength_range(materials, *, unit: str = "m"):
    """Return the wavelength interval shared by every material, or ``None``.

    Parameters
    ----------
    materials:
        Material names from the bundled database.
    unit:
        ``"m"`` (default, metres), ``"um"`` (micrometres) or ``"nm"``.

    Returns
    -------
    tuple[float, float] | None
        ``(low, high)`` in ``unit``, or ``None`` when the table ranges do not
        overlap.  A single shared endpoint counts as an overlap.
    """
    material_list = list(materials)
    if not material_list:
        raise ValueError("Material list cannot be empty or None.")
    factor = _unit_factor(unit)

    low = -np.inf
    high = np.inf
    for name in material_list:
        table_low, table_high = _table_range_um(name)
        low = max(low, table_low)
        high = min(high, table_high)
        if low > high:
            return None
    return low * factor, high * factor

"""Host-side checks before a table is differentiated (GD, GDD, TOD)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .interp import make_tabulated
from .types import Gridded, Tabulated

__all__ = ["SmoothnessReport", "check_smooth_for_derivatives", "find_dispersion_kinks", "smooth_material"]

#: Highest wavelength derivative that is continuous enough for each interpolation.
_MAX_ORDER = {"linear": 0, "pchip": 1, "cubic": 2}


class SmoothnessReport(NamedTuple):
    """``ok`` is False when derivatives of the requested order are wrong or noisy; ``message`` says why."""

    ok: bool
    is_linear: bool
    kink_wavelength_m: np.ndarray
    max_ratio: float
    message: str


def find_dispersion_kinks(wavelength, n, *, rel_threshold: float = 10.0) -> np.ndarray:
    """Knots where the slope of ``n`` jumps far more than next to them: joints between two data sources.

    The jump of the slope at every knot is compared with the median jump of its eight neighbours.
    """
    x, n = np.asarray(wavelength, float), np.asarray(n, float)
    if x.size < 6:
        return np.empty(0)
    slope = np.diff(n) / np.diff(x)
    span = (x[2:] - x[:-2]) / 2
    curvature = np.abs(np.diff(slope)) / span
    floor = 1e-6 * np.abs(slope).max() / (x[-1] - x[0]) + 1e-300
    ratio = np.empty_like(curvature)
    for i in range(curvature.size):
        near = np.r_[curvature[max(0, i - 5) : max(0, i - 1)], curvature[i + 2 : i + 6]]
        ratio[i] = curvature[i] / max(np.median(near) if near.size else np.inf, floor)
    hits = np.flatnonzero(ratio > rel_threshold)
    return x[hits + 1]


def _joint_ratio(x, n):
    slope = np.diff(n) / np.diff(x)
    c = np.abs(np.diff(slope))
    return float(c.max() / max(np.median(c), 1e-300)) if c.size else 0.0


def check_smooth_for_derivatives(material, wl_min_m: float, wl_max_m: float, *, order: int = 2) -> SmoothnessReport:
    """May phase derivatives up to ``order`` be trusted for ``material`` in this wavelength range?"""
    empty = np.empty(0)
    name = getattr(getattr(material, "meta", None), "name", "") or type(material).__name__
    if isinstance(material, Gridded):
        return SmoothnessReport(False, False, empty, 0.0, f"{name}: a tabulated stack has no dispersion; pass the stack before tabulate()")
    if not isinstance(material, Tabulated):
        return SmoothnessReport(True, False, empty, 0.0, "")
    x, n = np.asarray(material.wavelength_m, float), np.asarray(material.n, float)
    inside = (x >= wl_min_m) & (x <= wl_max_m)
    lo, hi = max(0, np.argmax(inside) - 6), min(x.size, x.size - np.argmax(inside[::-1]) + 6)
    kinks = find_dispersion_kinks(x[lo:hi], n[lo:hi])
    kinks = kinks[(kinks >= wl_min_m) & (kinks <= wl_max_m)]
    problems = []
    allowed = _MAX_ORDER[material.interp]
    if order > allowed:
        what = {1: "GD", 2: "GDD"}.get(order, "TOD and higher orders")
        fix = "a dispersion model" if order > 2 else "interp='cubic' or a dispersion model"
        problems.append(f"{material.interp} interpolation gives wrong {what}; use {fix}")
    if wl_min_m < x[0] or wl_max_m > x[-1]:
        problems.append(f"the table ends at {x[0] * 1e9:.0f} to {x[-1] * 1e9:.0f} nm and is constant outside")
    if kinks.size and order >= 2:
        problems.append(f"the table has a kink at {', '.join(f'{k * 1e9:.1f} nm' for k in kinks[:3])} (joined data sources?)")
    return SmoothnessReport(
        not problems,
        material.interp == "linear",
        kinks,
        _joint_ratio(x[lo:hi], n[lo:hi]),
        f"{name}: " + "; ".join(problems) if problems else "",
    )


def smooth_material(
    material: Tabulated,
    *,
    interp: str = "cubic",
    space: str = "energy",
    max_knots: int = 40,
    wl_min_m: float | None = None,
    wl_max_m: float | None = None,
) -> Tabulated:
    """A smooth copy of a dense table for phase derivatives.

    Float32 tables carry rounding noise that a spline through every point turns into GDD noise. This thins the table to at
    most ``max_knots`` points in the given range before it builds the spline.
    """
    x = np.asarray(material.wavelength_m, float)
    keep = np.flatnonzero((x >= (wl_min_m or x[0])) & (x <= (wl_max_m or x[-1])))
    if keep.size < 4:
        raise ValueError("fewer than 4 table points in this range")
    pick = keep[np.unique(np.linspace(0, keep.size - 1, min(max_knots, keep.size)).round().astype(int))]
    return make_tabulated(material.wavelength_m[pick], material.n[pick], material.k[pick], interp=interp, space=space, meta=material.meta)

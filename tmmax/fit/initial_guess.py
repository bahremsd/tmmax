"""Start values from the fringes of a transmission spectrum (host side, NumPy and SciPy).

Method and formulas: R. Swanepoel, J. Phys. E 16, 1214 (1983). Assumptions: normal incidence, a uniform film with small ``k`` on a thick
transparent substrate whose back side also reflects. The result is a start for :func:`least_squares`, not an answer.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

__all__ = ["SwanepoelResult", "cauchy_start", "substrate_index_from_transmission", "swanepoel"]


class SwanepoelResult(NamedTuple):
    """One entry per fringe extremum, longest wavelength first."""

    wavelength: np.ndarray
    kind: np.ndarray  # +1 maximum of T, -1 minimum
    T_max: np.ndarray
    T_min: np.ndarray
    n: np.ndarray
    order: np.ndarray  # 2 n d = order * wavelength
    d: float
    d_std: float
    d_first: float  # from neighbouring extrema, before the orders are fixed
    k: np.ndarray | None


def substrate_index_from_transmission(T_sub) -> np.ndarray:
    """Index of a transparent slab from its transmittance ``T = 2 s / (s^2 + 1)``."""
    inv = 1 / np.asarray(T_sub, float)
    return inv + np.sqrt(np.maximum(inv * inv - 1, 0))


def _envelope(x, points, values):
    from scipy.interpolate import PchipInterpolator

    inside = np.clip(x, points[0], points[-1])
    return PchipInterpolator(points, values)(inside)


def _absorption(n, s, T_M):
    """``exp(-alpha d)`` from the upper envelope."""
    E = 8 * n**2 * s / T_M + (n**2 - 1) * (n**2 - s**2)
    root = np.sqrt(np.maximum(E**2 - (n**2 - 1) ** 3 * (n**2 - s**4), 0))
    return (E - root) / ((n - 1) ** 3 * (n - s**2))


def swanepoel(
    wavelength, T, substrate_index, *, min_prominence: float = 0.01, min_extrema: int = 4, with_absorption: bool = False
) -> SwanepoelResult:
    """Thickness and index of a film from the maxima and minima of its transmittance.

    ``wavelength`` in metres, ascending; ``T`` as a fraction, smooth (filter noisy data first); ``substrate_index`` a number or an
    array of the same length.
    """
    from scipy.signal import find_peaks

    wl, T = np.asarray(wavelength, float), np.asarray(T, float)
    s = np.broadcast_to(np.asarray(substrate_index, float), wl.shape) if np.ndim(substrate_index) == 0 else np.asarray(substrate_index, float)
    if s.shape != wl.shape or T.shape != wl.shape:
        raise ValueError(f"wavelength, T and substrate_index need one shape, got {wl.shape}, {T.shape}, {s.shape}")
    if (np.diff(wl) <= 0).any():
        raise ValueError("wavelengths must be ascending")
    hi, lo = (find_peaks(v, prominence=min_prominence)[0] for v in (T, -T))
    if hi.size < 2 or lo.size < 2 or hi.size + lo.size < min_extrema:
        raise ValueError(f"found {hi.size} maxima and {lo.size} minima; the envelope method needs at least {min_extrema} fringes")
    index = np.concatenate([hi, lo])
    kind = np.concatenate([np.ones(hi.size, int), -np.ones(lo.size, int)])
    longest_first = np.argsort(-index)
    index, kind = index[longest_first], kind[longest_first]
    x, sub = wl[index], s[index]
    T_M, T_m = _envelope(x, wl[hi], T[hi]), _envelope(x, wl[lo], T[lo])
    N = 2 * sub * (T_M - T_m) / (T_M * T_m) + (sub**2 + 1) / 2
    n = np.sqrt(N + np.sqrt(np.maximum(N**2 - sub**2, 0)))
    first = x[:-2] * x[2:] / (2 * (x[:-2] * n[2:] - x[2:] * n[:-2]))
    d_first = float(np.median(first[first > 0])) if (first > 0).any() else float("nan")
    # neighbouring extrema differ by half an order; pick the first order that makes all thicknesses agree
    whole = kind[0] == (1 if n[0] > sub[0] else -1)  # maxima have whole orders when n_film > n_substrate
    start = np.arange(1, 200) if whole else np.arange(200) + 0.5
    thickness = (start[:, None] + 0.5 * np.arange(x.size)) * x / (2 * n)
    spread = thickness.std(1) / thickness.mean(1)
    order = start[np.argmin(spread)] + 0.5 * np.arange(x.size)
    each = order * x / (2 * n)
    d = float(each.mean())
    n = order * x / (2 * d)
    k = None
    if with_absorption:
        k = -np.log(np.clip(_absorption(n, sub, T_M), 1e-12, 1)) / d * x / (4 * np.pi)
    return SwanepoelResult(x, kind, T_M, T_m, n, order, d, float(each.std(ddof=1)), d_first, k)


def cauchy_start(res: SwanepoelResult) -> dict[str, float]:
    """``{"d", "a", "b_um2"}``: the least-squares line ``n = a + b / wavelength^2`` (wavelength in micrometres)."""
    x = 1 / (res.wavelength * 1e6) ** 2
    b, a = np.polyfit(x, res.n, 1)
    return {"d": res.d, "a": float(a), "b_um2": float(b)}

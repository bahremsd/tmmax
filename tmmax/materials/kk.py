"""Kramers-Kronig: the real part of a permittivity from its imaginary part.

The matrix is exact for an ``eps2`` that is a straight line between grid points, also at the principal value. It is built once with NumPy and then
used as data.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import units
from .evaluate import nk

__all__ = ["KKOperator", "KKReport", "check_passivity", "eps1_from_eps2", "kk_check", "make_kk_operator"]


class KKOperator(NamedTuple):
    """``eps1(targets) = eps_ref + matrix @ eps2(grid)``."""

    grid_eV: Array  # (n,)
    targets_eV: Array  # (m,)
    matrix: Array  # (m, n)
    anchor_eV: Array | None  # None: eps_ref is eps_inf; otherwise eps_ref = eps1(anchor)


def _rows(targets, x):
    """``(2/pi) P int xi eps2(xi) / (xi^2 - E^2) d xi`` for hat functions on ``x``."""
    E = np.atleast_1d(targets)[:, None]

    def log(y):
        return np.log(np.where(y > 0, y, 1))  # the logarithms of a node on the target cancel between its two segments

    minus, plus = log(np.abs(x[None] - E)), log(np.abs(x[None] + E))
    x1, x2 = x[:-1], x[1:]
    h = x2 - x1
    K = np.zeros((E.shape[0], x.size))
    d_minus, d_plus = minus[:, 1:] - minus[:, :-1], plus[:, 1:] - plus[:, :-1]
    # eps2 = a + b xi on a segment: left node a = x2/h, b = -1/h; right node a = -x1/h, b = 1/h
    for a, b, column in ((x2 / h, -1 / h, slice(0, -1)), (-x1 / h, 1 / h, slice(1, None))):
        K[:, column] += 0.5 * (a + b * E) * d_minus + 0.5 * (a - b * E) * d_plus + b * h
    return 2 / np.pi * K


def make_kk_operator(grid_eV, *, targets_eV=None, anchor_eV=None) -> KKOperator:
    """Build the matrix for an ascending energy grid in eV (host side).

    ``eps2`` is taken as zero outside the grid, so the grid must cover the absorption. If it cannot, give ``anchor_eV``, an energy where ``eps1`` is
    known: the result then depends much less on the missing part.
    """
    x = np.asarray(grid_eV, float)
    if x.ndim != 1 or x.size < 3 or x[0] < 0 or (np.diff(x) <= 0).any():
        raise ValueError("grid_eV must be ascending, not negative, with at least 3 points")
    targets = x if targets_eV is None else np.atleast_1d(np.asarray(targets_eV, float))
    K = _rows(targets, x)
    if anchor_eV is not None:
        K = K - _rows(np.array([float(anchor_eV)]), x)
    dtype = jnp.result_type(float)
    return KKOperator(
        jnp.asarray(x, dtype), jnp.asarray(targets, dtype), jnp.asarray(K, dtype), None if anchor_eV is None else jnp.asarray(anchor_eV, dtype)
    )


def eps1_from_eps2(op: KKOperator, eps2, eps_ref) -> Array:
    """``eps1 (..., m)`` from ``eps2 (..., n)`` on the grid. Pure."""
    return eps_ref + jnp.asarray(eps2) @ op.matrix.T


class KKReport(NamedTuple):
    """Comparison of the stored index with the one that follows from its absorption."""

    wavelength_m: np.ndarray
    n_data: np.ndarray
    n_kk: np.ndarray
    max_abs_dev: float  # in the inner part of the range
    excluded_fraction: float  # of the range, at both ends


def kk_check(material, *, wl_min_m, wl_max_m, n_points: int = 1500, anchor_wavelength_m=None, exclude=0.1) -> KKReport:
    """Is the index of a material consistent with its own absorption? (host side)

    A table never covers all energies. The missing absorption is replaced by an anchor in the middle of the range, so a smooth difference towards the
    ends is normal; a step or a wrong slope inside the range is not.
    """
    hc = units.HC_EV_M
    E = np.linspace(hc / wl_max_m, hc / wl_min_m, n_points)
    z = np.asarray(nk(material, jnp.asarray(hc / E)), complex)
    eps = z**2
    anchor = (E[0] + E[-1]) / 2 if anchor_wavelength_m is None else hc / anchor_wavelength_m
    K = _rows(E, E) - _rows(np.array([anchor]), E)
    eps1 = np.interp(anchor, E, eps.real) + K @ eps.imag
    n_kk = np.sqrt(eps1 + 1j * eps.imag).real
    cut = int(exclude * n_points)
    inner = slice(cut, n_points - cut)
    order = np.argsort(hc / E)
    return KKReport((hc / E)[order], z.real[order], n_kk[order], float(np.abs(n_kk - z.real)[inner].max()), 2 * exclude)


def check_passivity(material, *, wavelengths=None, atol: float = 1e-12) -> tuple[str, ...]:
    """Problems that a passive material must not have: gain, NaN, a table that is not ascending (host side)."""
    messages = []
    table = getattr(material, "wavelength_m", None)
    if table is not None and (np.diff(np.asarray(table, float)) <= 0).any():
        messages.append("wavelengths are not ascending")
    wl = np.asarray(table if wavelengths is None else wavelengths, float)
    z = np.asarray(nk(material, jnp.asarray(wl)))
    if not np.isfinite(z).all():
        messages.append("the index is not finite")
    elif (z.imag < -atol).any():
        messages.append(f"k is negative (down to {z.imag.min():.2g}); that is gain")
    return tuple(messages)

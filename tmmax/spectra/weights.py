"""Exact weights for spectral integrals.

With ``f`` linear between grid points and ``g`` linear between table points, ``int f g`` is a sum of cubics
over the union of both knot sets. Collecting the terms per grid point gives weights that depend only on the
grid and the table: ``int f g = sum_i w_i f(wl_i)``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["integrate", "make_spectral_weights", "spectral_weights", "weights_coverage"]

_OUTSIDE = ("zero", "hold", "linear")


def _check_axis(x, name):
    x = np.asarray(x, float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all() or not np.all(np.diff(x) > 0):
        raise ValueError(f"{name} must be 1-D, finite, strictly increasing, with at least 2 points")
    if x[-1] > 1e-2:
        raise ValueError(f"{name} must be in metres; the largest value is {x[-1]:g} (nm? use 1e-9)")
    return x


def make_spectral_weights(wavelengths, table, *, outside: str = "zero", dtype=None) -> Array:
    """Weights ``w (n_wl,)`` (or ``(n_wl, C)``) with ``sum_i w_i f(wl_i) = int f(wl) g(wl) dwl``.

    Host side, float64 inside; build them once per grid. ``table`` is ``(wavelength (K,), g (K,) or (K, C))`` in
    metres. ``outside`` says what ``g`` is beyond its table: ``"zero"``, ``"hold"`` (end value) or ``"linear"`` (end
    slope, floored at 0). Parts of ``g`` outside the grid are lost; see :func:`weights_coverage`.
    """
    w = spectral_weights(wavelengths, table, outside)
    return jnp.asarray(w, jnp.result_type(float) if dtype is None else dtype)


def spectral_weights(wavelengths, table, outside: str = "zero") -> np.ndarray:
    """:func:`make_spectral_weights` as a float64 NumPy array."""
    if outside not in _OUTSIDE:
        raise ValueError(f"outside must be one of {_OUTSIDE}, got {outside!r}")
    x = _check_axis(wavelengths, "wavelengths")
    tx = _check_axis(table[0], "the table wavelength")
    g = np.asarray(table[1], float)
    flat = g.ndim == 1
    g = g.reshape(tx.size, -1)
    slope = np.diff(g, axis=0) / np.diff(tx)[:, None]

    knots = np.unique(np.concatenate([x, tx[(tx > x[0]) & (tx < x[-1])]]))
    if outside == "linear":  # the floor at 0 adds a knot where an extended end line crosses it
        with np.errstate(divide="ignore", invalid="ignore"):
            roots = np.concatenate([tx[0] - g[0] / slope[0], tx[-1] - g[-1] / slope[-1]])
        roots = roots[np.isfinite(roots) & (roots > x[0]) & (roots < x[-1])]
        knots = np.unique(np.concatenate([knots, roots]))
    a, b = knots[:-1], knots[1:]
    m = (a + b) / 2
    seg = np.clip(np.searchsorted(tx, m) - 1, 0, tx.size - 2)
    cell = np.clip(np.searchsorted(x, m) - 1, 0, x.size - 2)
    below, above = m < tx[0], m > tx[-1]

    def value(t):
        inner = g[seg] + slope[seg] * (t - tx[seg])[:, None]
        if outside == "linear":
            return np.where((below | above)[:, None], np.maximum(inner, 0), inner)
        left, right = (g[0], g[-1]) if outside == "hold" else (0.0, 0.0)
        return np.where(below[:, None], left, np.where(above[:, None], right, inner))

    ends = value(a), value(m), value(b)
    hat = lambda t: (t - x[cell]) / (x[cell + 1] - x[cell])  # noqa: E731
    s = hat(a), hat(m), hat(b)
    simpson = ((b - a) / 6)[:, None]
    upper = simpson * sum(c * p * h[:, None] for c, p, h in zip((1, 4, 1), ends, s))
    lower = simpson * sum(c * p * (1 - h)[:, None] for c, p, h in zip((1, 4, 1), ends, s))
    w = np.zeros((x.size, g.shape[1]))
    np.add.at(w, cell, lower)
    np.add.at(w, cell + 1, upper)
    return w[:, 0] if flat else w


def integrate(values, weights, *, axis: int = -1) -> Array:
    """``sum_i values_i weights_i`` over the wavelength axis; a trailing channel axis of the weights is kept."""
    return jnp.tensordot(values, weights, axes=(axis, 0))


def weights_coverage(weights, table) -> Array:
    """Fraction of ``int g`` that the grid covers: 1.0 when the grid spans the whole table."""
    return jnp.sum(weights, axis=0) / np.trapezoid(np.asarray(table[1]), np.asarray(table[0]), axis=0)

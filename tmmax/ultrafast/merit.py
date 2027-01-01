"""Merit functions for coatings with a prescribed phase. Every error is in units of its tolerance, squared and averaged."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..core.types import PolPair
from ..optim import Term, smooth_max, smooth_min

__all__ = [
    "band_weights",
    "dispersive_mirror_merit",
    "dispersive_mirror_term",
    "gd_error",
    "gd_term",
    "gdd_error",
    "gdd_ripple",
    "gdd_term",
    "phase_error",
    "reflectance_error",
    "reflectance_floor",
]


def _weights(weights, like):
    return jnp.broadcast_to(1.0 if weights is None else jnp.asarray(weights), jnp.shape(like))


def _error(value, target, tolerance, weights):
    """``((value - target) / tolerance, weights)``; the error is 0, with a zero gradient, where the weight is 0."""
    e = (jnp.asarray(value) - target) / tolerance
    w = _weights(weights, e)
    return jnp.where(w > 0, e, 0), w


def _mean(x, w, axis=None, keepdims=False):
    total = jnp.sum(w, axis=axis, keepdims=keepdims)
    return jnp.sum(w * x, axis=axis, keepdims=keepdims) / jnp.where(total > 0, total, 1)


def gd_error(gd, gd_target, *, weights=None, tolerance=1.0, free_offset: bool = True, offset_axis=-1) -> Array:
    """Mean squared group-delay error.

    A constant delay does not change a pulse, so by default the best offset is removed: one per curve (``offset_axis=-1``) or one for all
    (``None``).
    """
    e, w = _error(gd, gd_target, tolerance, weights)
    if free_offset:
        e = e - _mean(e, w, offset_axis, True)
    return _mean(e**2, w)


def gdd_error(gdd, gdd_target, *, tolerance, weights=None) -> Array:
    """Mean squared GDD error."""
    e, w = _error(gdd, gdd_target, tolerance, weights)
    return _mean(e**2, w)


def phase_error(phase, phase_target, omega, *, weights=None, tolerance=1.0, free_constant: bool = True, free_linear: bool = True) -> Array:
    """Mean squared phase error of unwrapped or wrapped phases, without the parts that only shift a pulse or its carrier."""
    e = jnp.unwrap(jnp.asarray(phase) - phase_target, axis=-1)
    w = _weights(weights, e)
    x = jnp.broadcast_to(jnp.asarray(omega), e.shape)
    if free_linear:
        x = x - _mean(x, w, -1, True)
        centred = e - _mean(e, w, -1, True)
        spread = _mean(x * x, w, -1, True)
        e = e - x * _mean(x * centred, w, -1, True) / jnp.where(spread > 0, spread, 1)
    if free_constant:
        e = e - _mean(e, w, -1, True)
    return _mean((e / tolerance) ** 2, w)


def reflectance_error(power, r_target, *, tolerance, weights=None) -> Array:
    """Mean squared error of R (or T) on both sides of the target."""
    e, w = _error(power, r_target, tolerance, weights)
    return _mean(e**2, w)


def reflectance_floor(power, r_min, *, tolerance, weights=None, beta=None) -> Array:
    """Penalty only where the power is below ``r_min``; smooth, with sharpness ``beta`` (default ``5 / tolerance``)."""
    beta = 5 / tolerance if beta is None else beta
    below, w = _error(r_min, power, 1.0, weights)
    return _mean((jax.nn.softplus(beta * below) / beta / tolerance) ** 2, w)


def gdd_ripple(gdd, *, tolerance, weights=None, beta=None) -> Array:
    """Squared peak-to-peak GDD in units of the tolerance (smooth maximum minus smooth minimum)."""
    x = jnp.asarray(gdd) / tolerance
    beta = 20.0 if beta is None else beta * tolerance
    where = None if weights is None else jnp.broadcast_to(jnp.asarray(weights) > 0, x.shape)
    return (smooth_max(x, beta, where=where) - smooth_min(x, beta, where=where)) ** 2


def _stacked(disp, name):
    return jnp.stack([getattr(disp.s, name), getattr(disp.p, name)]) if isinstance(disp, PolPair) else getattr(disp, name)


def dispersive_mirror_merit(disp, *, r_min, r_tol, gdd_target, gdd_tol, weights=None) -> Array:
    """Reflectance floor plus GDD error of a ``Dispersion`` or a ``PolPair`` of them."""
    floor = reflectance_floor(_stacked(disp, "power"), r_min, tolerance=r_tol, weights=weights)
    return floor + gdd_error(_stacked(disp, "gdd"), gdd_target, tolerance=gdd_tol, weights=weights)


def band_weights(wavelength, lo_m, hi_m, *, power=None, min_power=0.0) -> Array:
    """1 inside the band and 0 outside; with ``power`` also 0 where the light is too weak to have a phase."""
    wl = jnp.asarray(wavelength)
    inside = (wl >= lo_m) & (wl <= hi_m)
    if power is not None:
        inside = inside & (jnp.asarray(power) >= min_power)
    return inside.astype(wl.dtype)


class _Data(NamedTuple):
    target: Any
    tolerance: Any
    weights: Any
    r_min: Any = None
    r_tol: Any = None


def _gd_free(obs, d):
    return gd_error(_stacked(obs, "gd"), d.target, weights=d.weights, tolerance=d.tolerance)


def _gd_fixed(obs, d):
    return gd_error(_stacked(obs, "gd"), d.target, weights=d.weights, tolerance=d.tolerance, free_offset=False)


def _gdd(obs, d):
    return gdd_error(_stacked(obs, "gdd"), d.target, tolerance=d.tolerance, weights=d.weights)


def _mirror(obs, d):
    return dispersive_mirror_merit(obs, r_min=d.r_min, r_tol=d.r_tol, gdd_target=d.target, gdd_tol=d.tolerance, weights=d.weights)


def gd_term(gd_target, *, weights=None, tolerance=1.0, weight=1.0, free_offset: bool = True) -> Term:
    """:func:`gd_error` as a term for ``tmmax.optim.objective(terms, dispersion_at(...))``."""
    return Term(_gd_free if free_offset else _gd_fixed, _Data(gd_target, tolerance, weights), weight, name="gd")


def gdd_term(gdd_target, *, tolerance, weights=None, weight=1.0) -> Term:
    """:func:`gdd_error` as a term."""
    return Term(_gdd, _Data(gdd_target, tolerance, weights), weight, name="gdd")


def dispersive_mirror_term(*, r_min, r_tol, gdd_target, gdd_tol, weights=None, weight=1.0) -> Term:
    """:func:`dispersive_mirror_merit` as a term."""
    return Term(_mirror, _Data(gdd_target, gdd_tol, weights, r_min, r_tol), weight, name="dispersive mirror")

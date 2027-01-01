"""Roots of small functions with a fixed number of steps, so that they can be mapped and differentiated. Real and complex unknowns."""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from jax import Array, lax

__all__ = ["bisect_scan", "newton_scan", "root_implicit"]


def _slope(f, x, params):
    holomorphic = jnp.issubdtype(x.dtype, jnp.complexfloating)
    return jax.grad(lambda y: f(y, params), holomorphic=holomorphic)(x)


def newton_scan(f: Callable, x0, params, *, n_iter: int = 20, max_step=None) -> Array:
    """Newton's method for the scalar equation ``f(x, params) = 0`` (holomorphic in ``x`` if ``x0`` is complex)."""
    x0 = jnp.asarray(x0)

    def step(x, _):
        slope = _slope(f, x, params)
        dx = f(x, params) / jnp.where(slope == 0, 1, slope)
        if max_step is not None:
            size = jnp.abs(dx)
            dx = dx * jnp.minimum(1, max_step / jnp.where(size == 0, 1, size))
        new = x - dx
        return jnp.where(jnp.isfinite(new), new, x).astype(x0.dtype), None

    return lax.scan(step, x0, None, length=n_iter)[0]


def bisect_scan(f: Callable, lo, hi, params, *, n_iter: int = 60) -> Array:
    """Real root between ``lo`` and ``hi``; NaN when ``f`` has the same sign at both ends."""
    lo, hi = jnp.broadcast_arrays(jnp.asarray(lo, jnp.result_type(float)), jnp.asarray(hi, jnp.result_type(float)))
    f_lo = f(lo, params)
    ok = f_lo * f(hi, params) <= 0

    def halve(ends, _):
        a, b = ends
        m = (a + b) / 2
        left = f(m, params) * f_lo > 0
        return (jnp.where(left, m, a), jnp.where(left, b, m)), None

    (a, b), _ = lax.scan(halve, (lo, hi), None, length=n_iter)
    return jnp.where(ok, (a + b) / 2, jnp.nan)


def root_implicit(f: Callable, solver: Callable, x0, params) -> Array:
    """``solver(f, x0, params)`` with the gradient of the implicit function theorem: exact at the root and cheap, whatever the solver does."""
    x = lax.stop_gradient(solver(f, x0, jax.tree_util.tree_map(lax.stop_gradient, params)))
    slope = lax.stop_gradient(_slope(f, x, params))
    # one more Newton step whose value is zero but whose derivative is -f_params / f_x
    return x - f(x, params) / slope + lax.stop_gradient(f(x, params) / slope)

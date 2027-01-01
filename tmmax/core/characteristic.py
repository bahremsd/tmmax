"""Characteristic matrix of a sub-stack: tangential fields at its top from those at its bottom."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array, lax

from .kz import normal_q

__all__ = ["admittance", "characteristic_matrix", "characteristic_rt"]


def admittance(nk, q, polarization: str) -> Array:
    """Tilted optical admittance in units of the vacuum admittance: ``q`` for s, ``eps / q`` for p."""
    return q if polarization == "s" else nk * nk / q


def characteristic_matrix(nk, thickness, k0, xi, *, polarization: str) -> Array:
    """``M (..., 2, 2)`` with ``(E, H)_top = M (E, H)_bottom``; ``nk (..., N)`` holds the layers only.

    ``M_j = [[cos d, -i sin d / Y], [-i Y sin d, cos d]]`` for the time factor ``exp(-i w t)``; ``det M = 1``. The entries grow exponentially in
    opaque layers, so use this for analytic work and the solver for spectra.
    """
    nk = jnp.asarray(nk)
    q = normal_q(jnp.concatenate([nk[..., :1], nk, nk[..., :1]], -1), xi)[..., 1:-1]
    delta = jnp.asarray(k0)[..., None] * q * jnp.asarray(thickness)
    Y = admittance(nk, q, polarization)
    c, s = jnp.cos(delta), jnp.sin(delta)
    m = jnp.stack([jnp.stack([c, -1j * s / Y], -1), jnp.stack([-1j * Y * s, c], -1)], -2)
    m = jnp.moveaxis(m, -3, 0)
    total, _ = lax.scan(lambda a, b: (a @ b, None), m[0], m[1:])
    return total


def characteristic_rt(M, y_in, y_out) -> tuple[Array, Array]:
    """``(r, t)`` of the tangential E field between half-spaces with admittances ``y_in`` and ``y_out`` (so ``r_p`` has the opposite sign of the solver)."""
    B, C = M[..., 0, 0] + M[..., 0, 1] * y_out, M[..., 1, 0] + M[..., 1, 1] * y_out
    return (y_in * B - C) / (y_in * B + C), 2 * y_in / (y_in * B + C)

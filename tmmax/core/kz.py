"""In-plane wavevector ``xi = kx/k0`` and the physical branch of ``q_j = sqrt(eps_j - xi^2)``.

This is the only place that decides which root of the normal wavevector is the forward one. There
is no ``arcsin``: an angle is turned into ``xi = n0 sin(theta0)`` once, at the edge, and ``xi`` may be
complex at kernel level.

Branch rules:

- interior layers use the root that decays downwards (``Im q >= 0``), so ``|exp(i k0 q d)| <= 1``;
- the two half-spaces use :func:`is_forward`: Byrnes' rule for passive media and the root whose
  energy flows away from the stack for gain media.

Everything is pure and dtype-following; ``jit``, ``vmap`` and ``grad`` work.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

__all__ = [
    "angle_from_xi",
    "branch_flags",
    "choose_branch",
    "is_forward",
    "normal_q",
    "q0_from_angle",
    "xi_from_angle",
]


def xi_from_angle(n_in: ArrayLike, theta: ArrayLike) -> Array:
    """``n_in * sin(theta)``: the conserved in-plane wavevector for an angle in radians."""
    return jnp.multiply(n_in, jnp.sin(theta))


def q0_from_angle(n_in: ArrayLike, theta: ArrayLike) -> Array:
    """``n_in * cos(theta)``, computed directly so that grazing angles keep their precision."""
    return jnp.multiply(n_in, jnp.cos(theta))


def angle_from_xi(n_in: ArrayLike, xi: ArrayLike) -> Array:
    """Angle in radians for display. Lossy near 90 degrees, so never feed it back into the core."""
    return jnp.arcsin(jnp.divide(xi, n_in))


def is_forward(w: ArrayLike, eps: ArrayLike, *, tol: ArrayLike | None = None) -> Array:
    """Return ``True`` where ``w`` is the forward-travelling root of a half-space.

    Arguments
    ---------
    w:
        Normal wave component ``n cos(theta)`` (or ``q``); real or complex.
    eps:
        Relative permittivity ``n ** 2`` of the same medium. ``Im eps >= 0`` marks a passive
        medium; ``Im eps < 0`` marks gain.
    tol:
        Threshold on ``|Im w|`` below which the wave counts as propagating and the sign of
        ``Re w`` decides. The legacy functions pass it explicitly. With ``None`` a relative,
        dtype-based tolerance is used for ``w`` and for the sign of ``Im eps``.
    """
    w = jnp.asarray(w)
    eps = jnp.asarray(eps)
    if tol is None:
        fine = 100 * jnp.finfo(w.dtype).eps
        passive = jnp.imag(eps) >= -fine * jnp.abs(eps)
        return jnp.where(passive, _decaying(w, fine * (jnp.abs(w) + 1)), jnp.real(w) >= 0)
    tol = jnp.asarray(tol, dtype=jnp.real(w).dtype)
    passive = jnp.imag(eps) >= 0
    return jnp.where(passive, _decaying(w, tol), jnp.real(w) > 0)


def _decaying(w, tol):
    return jnp.where(jnp.abs(jnp.imag(w)) > tol, jnp.imag(w) > 0, jnp.real(w) > 0)


def choose_branch(q: Array, eps: Array) -> Array:
    """Flip each root of ``q (..., N+2)`` to the physical one (see the module docstring)."""
    half = np.zeros(q.shape[-1], bool)
    half[[0, -1]] = True
    tol = 100 * jnp.finfo(q.dtype).eps * (jnp.abs(q) + 1)
    return jnp.where(jnp.where(half, is_forward(q, eps), _decaying(q, tol)), q, -q)


def normal_q(nk: Array, xi: ArrayLike, *, q0: ArrayLike | None = None) -> Array:
    """Normal wavevectors ``q_j = kz_j / k0`` of all media, ``(..., N+2)`` complex.

    ``nk`` is ``(..., N+2)``; ``xi`` and ``q0`` have shape ``(...)``. Give ``q0 = n0 cos(theta0)`` when
    an angle is known: ``q_j^2 = q0^2 + (eps_j - eps_0)`` keeps full precision near grazing incidence.
    At ``q = 0`` exactly, ``q`` is replaced by ``i sqrt(machine eps) |n|`` so that values and gradients stay finite.
    """
    dtype = jnp.result_type(nk, xi, 1j)
    nk = jnp.asarray(nk, dtype)
    eps = nk * nk
    if q0 is None:
        x = jnp.asarray(xi, dtype)[..., None]
        q2 = (nk - x) * (nk + x)  # a difference of squares loses digits near the critical angle
    else:
        first = nk[..., :1]
        q2 = jnp.asarray(q0, dtype)[..., None] ** 2 + (nk - first) * (nk + first)
    qmin2 = jnp.finfo(dtype).eps * (jnp.real(nk) ** 2 + jnp.imag(nk) ** 2)
    small = jnp.real(q2) ** 2 + jnp.imag(q2) ** 2 < qmin2**2
    q = jnp.sqrt(jnp.where(small, -qmin2 + 0j, q2))
    return choose_branch(q, eps)


def branch_flags(q: Array, eps: Array) -> Array:
    """``True`` where a half-space has gain, so its forward root is a convention, not a fact."""
    half = np.zeros(q.shape[-1], bool)
    half[[0, -1]] = True
    return jnp.logical_and(half, jnp.imag(eps) < -100 * jnp.finfo(q.dtype).eps * jnp.abs(eps))

"""Guided and leaky modes: solutions without incoming light.

With the characteristic matrix, ``[E, H]`` at the top is ``M [1, Y_exit]`` for a wave that leaves at the bottom. Nothing comes in from above when
``F(xi) = Y_top E + H = 0``. ``F`` is smooth in the effective index ``xi = kx / k0`` apart from the branch points of the two half-spaces, so Newton's method
with exact derivatives finds its zeros in the complex plane. Loss gives ``Im xi > 0``.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from ...api import Stack
from ...materials import resolve_nk
from ...roots import newton_scan, root_implicit

__all__ = ["ModeSet", "count_modes", "find_modes", "mode_function", "refine_mode"]


def _cos_sinc(z2):
    """``cos z`` and ``sin z / z`` as functions of ``z^2`` (no branch), both divided by ``exp(|Im z|)``."""
    small = jnp.abs(z2) < 1e-6
    z = jnp.sqrt(jnp.where(small, 1.0, z2))
    grow = lax.stop_gradient(jnp.abs(jnp.imag(z)))
    up, down = jnp.exp(1j * z - grow), jnp.exp(-1j * z - grow)
    c, s = (up + down) / 2, (up - down) / (2j * z)
    return jnp.where(small, 1 - z2 / 2, c), jnp.where(small, 1 - z2 / 6, s)


def outer_q(eps, xi, sheet: int) -> Array:
    """Normal wavevector in a half-space: ``sheet=1`` decays away from the stack (bound modes), ``-1`` is the other root (leaky modes)."""
    return 1j * jnp.sqrt(xi * xi - eps) if sheet == 1 else jnp.sqrt(eps - xi * xi)  # the branch cut lies where no wanted mode is


def layer_matrices(nk, thickness, k0, xi, polarization) -> Array:
    """Characteristic matrices ``(N, 2, 2)`` of the layers, each scaled by a constant so that nothing overflows."""
    eps = nk[1:-1] ** 2
    q2, a = eps - xi * xi, k0 * thickness
    c, s = _cos_sinc(q2 * a * a)
    upper, lower = (-1j * a * s, -1j * a * q2 * s) if polarization == "s" else (-1j * a * q2 * s / eps, -1j * a * eps * s)
    return jnp.stack([jnp.stack([c, upper], -1), jnp.stack([lower, c], -1)], -2)


def outer_admittance(eps, q, polarization):
    return q if polarization == "s" else eps / q


def _function(xi, params, polarization, sheet):
    stack, wavelength = params
    nk = resolve_nk(stack.materials, stack.layout, jnp.asarray(wavelength)[None])[0]
    eps = nk * nk
    q_top, q_bottom = outer_q(eps[0], xi, sheet[0]), outer_q(eps[-1], xi, sheet[1])
    # q_bottom multiplies the start vector for p, so that nothing is divided by zero at the light line
    start = jnp.stack([jnp.ones_like(xi), q_bottom]) if polarization == "s" else jnp.stack([q_bottom, eps[-1] * jnp.ones_like(xi)])
    M = layer_matrices(nk, stack.thickness, 2 * jnp.pi / wavelength, xi, polarization)
    v, _ = lax.scan(lambda v, m: (m @ v, None), start.astype(M.dtype), M, reverse=True)
    return q_top * v[0] + v[1] if polarization == "s" else eps[0] * v[0] + q_top * v[1]


def mode_function(xi, stack: Stack, wavelength, *, polarization: str = "s", sheet=(1, 1)) -> Array:
    """The function whose zeros are the modes, at one complex ``xi``. ``sheet`` picks the root in the first and in the last medium."""
    xi = jnp.asarray(xi).astype(jnp.result_type(float, 1j))
    return _function(xi, (stack, jnp.asarray(wavelength, jnp.result_type(float))), polarization, tuple(sheet))


@partial(jax.jit, static_argnames=("polarization", "sheet", "n_newton"))
def refine_mode(xi0, stack: Stack, wavelength, *, polarization: str = "s", sheet=(1, 1), n_newton: int = 30) -> Array:
    """The mode next to ``xi0``. Differentiable with respect to the stack and the wavelength (implicit function theorem)."""
    f = lambda x, p: _function(x, p, polarization, sheet)
    solver = lambda f, x, p: newton_scan(f, x, p, n_iter=n_newton, max_step=0.05)
    return root_implicit(f, solver, jnp.asarray(xi0).astype(jnp.result_type(float, 1j)), (stack, jnp.asarray(wavelength, jnp.result_type(float))))


class ModeSet(NamedTuple):
    """``neff (max_modes,)`` sorted by falling real part; unused places hold NaN and ``valid`` is ``False``."""

    neff: Array
    valid: Array


@partial(jax.jit, static_argnames=("polarization", "sheet", "n_seeds", "max_modes", "n_newton"))
def find_modes(
    stack: Stack,
    wavelength,
    *,
    xi_min,
    xi_max,
    polarization: str = "s",
    sheet=(1, 1),
    n_seeds: int = 128,
    max_modes: int = 16,
    n_newton: int = 40,
    seed_imag=1e-4,
    imag_max=0.5,
) -> ModeSet:
    """All modes with ``xi_min < Re xi < xi_max`` that Newton's method reaches from ``n_seeds`` points on this line.

    Bound modes lie between the larger outer index and the largest index of the layers. Check the number with :func:`count_modes`.
    """
    real = jnp.result_type(float)
    lo, hi = jnp.asarray(xi_min, real), jnp.asarray(xi_max, real)
    seeds = lo + (hi - lo) * (jnp.arange(n_seeds) + 0.5) / n_seeds + 1j * seed_imag
    params = stack, jnp.asarray(wavelength, real)
    f = lambda x, p: _function(x, p, polarization, sheet)
    width = (hi - lo) / 8
    x = jax.vmap(lambda s: newton_scan(f, s, params, n_iter=n_newton, max_step=width))(seeds)
    left = jax.vmap(lambda s: jnp.abs(f(s, params) / jax.grad(lambda y: f(y, params), holomorphic=True)(s)))(x)
    tol = 1e4 * jnp.finfo(real).eps
    good = (left < tol) & (x.real > lo) & (x.real < hi) & (jnp.abs(x.imag) < imag_max)
    order = jnp.argsort(jnp.where(good, -x.real, jnp.inf))
    x, good = x[order], good[order]
    near = jnp.abs(x[:, None] - x[None, :]) < 1e2 * tol
    first = ~jnp.any(jnp.tril(near, -1) & good[None, :], 1)
    keep = good & first
    rank = jnp.argsort(~keep, stable=True)[:max_modes]
    return ModeSet(jnp.where(keep[rank], x[rank], jnp.nan), keep[rank])


@partial(jax.jit, static_argnames=("polarization", "sheet", "n_points"))
def count_modes(stack: Stack, wavelength, *, box, polarization: str = "s", sheet=(1, 1), n_points: int = 4096) -> Array:
    """Number of modes inside ``box = (re_min, re_max, im_min, im_max)`` from the winding of the phase along its border.

    The box must not touch a light line (the index of an outer medium), where the function has a branch point.
    """
    a, b, c, d = (jnp.asarray(v, jnp.result_type(float)) for v in box)
    u = jnp.linspace(0, 1, n_points // 4, endpoint=False)
    path = jnp.concatenate([a + (b - a) * u + 1j * c, b + 1j * (c + (d - c) * u), b + (a - b) * u + 1j * d, a + 1j * (d + (c - d) * u)])
    values = jax.vmap(lambda x: mode_function(x, stack, wavelength, polarization=polarization, sheet=sheet))(path)
    return jnp.round(jnp.sum(jnp.angle(jnp.roll(values, -1) / values)) / (2 * jnp.pi)).astype(jnp.int32)

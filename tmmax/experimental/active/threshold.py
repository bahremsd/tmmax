"""Lasing threshold: the gain at which light comes out without light going in, a pole of ``t`` on the real wavelength axis."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from ...api import Stack, spectrum
from ...core import coherent_point
from ...materials import resolve_nk

__all__ = ["ThresholdResult", "cold_cavity_resonances", "lasing_threshold"]


class ThresholdResult(NamedTuple):
    """Threshold gain (1/m) and wavelength (m), the size of the residual, and whether the search converged."""

    gain: Array  # threshold gain of the active layers in 1/m
    wavelength: Array  # metres
    residual: Array  # |1/t|
    converged: Array


def _inverse_t(x, p, polarization):
    kappa, u = x
    stack, active, wl0, xi = p
    wl = wl0 * (1 + u)
    nk = resolve_nk(stack.materials, stack.layout, wl[None])[0]
    nk = nk.at[1:-1].add(-1j * kappa * active)
    f = 1 / coherent_point(nk, stack.thickness, wl, xi, polarization=polarization).t
    return jnp.stack([jnp.real(f), jnp.imag(f)])


@partial(jax.jit, static_argnames=("polarization", "n_iter"))
def lasing_threshold(
    stack: Stack, active, *, wavelength_guess, gain_guess=0.0, xi=0.0, polarization: str = "s", n_iter: int = 40, tol=1e-9
) -> ThresholdResult:
    """Smallest-step Newton search from a cold-cavity resonance (double precision needed).

    ``active (N,)`` weighs the gain of every layer, 1 for the active ones. The gain is added to the passive ``stack``. The result is differentiable with
    respect to thicknesses and materials. Feedback, saturation and heating are not modelled.
    """
    real = jnp.result_type(float)
    wl0 = jnp.asarray(wavelength_guess, real)
    p = stack, jnp.asarray(active, real), wl0, jnp.asarray(xi, real)
    f = lambda x, p: _inverse_t(x, p, polarization)
    x0 = jnp.stack([jnp.asarray(gain_guess, real) * wl0 / (4 * jnp.pi), jnp.zeros((), real)])
    frozen = jax.tree_util.tree_map(lax.stop_gradient, p)

    def step(x, _):
        dx = jnp.linalg.solve(jax.jacfwd(f)(x, frozen), f(x, frozen))
        size = jnp.maximum(jnp.abs(dx[0]) / 0.05, jnp.abs(dx[1]) / 0.02)
        new = x - dx / jnp.maximum(size, 1)
        return jnp.where(jnp.isfinite(new).all(), new, x), None

    x = lax.stop_gradient(lax.scan(step, x0, None, length=n_iter)[0])
    J = lax.stop_gradient(jax.jacfwd(f)(x, frozen))
    rest = f(x, p)
    x = x - jnp.linalg.solve(J, rest - lax.stop_gradient(rest))  # implicit function theorem
    left = jnp.sqrt(jnp.sum(rest**2))
    wl = wl0 * (1 + x[1])
    return ThresholdResult(4 * jnp.pi * x[0] / wl, wl, left, left < tol)


def cold_cavity_resonances(stack: Stack, wavelengths, *, xi=0.0, polarization: str = "s", n_max: int = 8) -> Array:
    """Wavelengths of the strongest transmission peaks on the grid, ``(n_max,)`` with NaN in unused places: starting points for the threshold."""
    wl = jnp.asarray(wavelengths)
    T = spectrum(stack, wl, xi=jnp.atleast_1d(jnp.asarray(xi, wl.dtype)), polarization=polarization).T[0]
    peak = jnp.concatenate([jnp.zeros(1, bool), (T[1:-1] > T[:-2]) & (T[1:-1] >= T[2:]), jnp.zeros(1, bool)])
    a, b, c = jnp.roll(T, 1), T, jnp.roll(T, -1)
    bend = a - 2 * b + c
    place = wl + (a - c) / (2 * jnp.where(bend == 0, 1, bend)) * jnp.gradient(wl)
    order = jnp.argsort(jnp.where(peak, -T, jnp.inf))[:n_max]
    return jnp.where(peak[order], place[order], jnp.nan)

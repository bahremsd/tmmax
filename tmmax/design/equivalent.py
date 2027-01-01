"""Analytic design tools: equivalent layer of a symmetric period, Herpin triplet, quarter-wave stop band."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..core.characteristic import characteristic_matrix
from ..materials import resolve_nk
from ..materials.evaluate import nk as evaluate
from ..optim import Param, levenberg_marquardt, make_space, multistart, random_starts
from ..stack import Stack

__all__ = ["EquivalentLayer", "HerpinResult", "equivalent_layer", "herpin_triplet", "qw_edges", "qw_stopband_halfwidth"]


class EquivalentLayer(NamedTuple):
    """A symmetric period acts as one layer of this admittance and phase; every field ``(n_angles, n_wl)``."""

    index: Array  # admittance; equal to the refractive index at normal incidence
    phase: Array  # Gamma with cos(Gamma) = M11; Re in [0, pi]
    stopband: Array  # |M11| > 1
    asymmetry: Array  # |M11 - M22|; anything but 0 means that the period is not symmetric


def _equivalent(M):
    half = (M[..., 0, 0] + M[..., 1, 1]) / 2
    gamma = jnp.arccos(half.astype(jnp.result_type(half, 1j)))
    gamma = jnp.where(jnp.imag(gamma) < 0, jnp.conj(gamma), gamma)
    return EquivalentLayer(jnp.sqrt(M[..., 1, 0] / M[..., 0, 1]), gamma, jnp.abs(jnp.real(half)) > 1, jnp.abs(M[..., 0, 0] - M[..., 1, 1]))


@partial(jax.jit, static_argnames=("polarization",))
def equivalent_layer(period: Stack, wavelengths, angles=None, *, xi=None, polarization: str = "s") -> EquivalentLayer:
    """Equivalent admittance and phase of a symmetric period such as ``0.5L H 0.5L`` (I. Epstein, J. Opt. Soc. Am. 42, 806 (1952)).

    The outer media of ``period`` only set the angle. In the stop band of a lossless period the index is imaginary.
    """
    if polarization not in ("s", "p"):
        raise ValueError(f"polarization must be 's' or 'p', got {polarization!r}")
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    index = resolve_nk(period.materials, period.layout, wl)
    theta = jnp.atleast_1d(jnp.asarray(0.0 if angles is None else angles))
    x = jnp.sin(theta)[:, None] * jnp.real(index[:, 0]) if xi is None else jnp.atleast_1d(jnp.asarray(xi))[:, None]
    x = jnp.broadcast_to(x, (x.shape[0], wl.shape[0]))
    one = lambda n, w, s: characteristic_matrix(n[1:-1], period.thickness, 2 * jnp.pi / w, s, polarization=polarization)
    return _equivalent(jax.vmap(jax.vmap(one), (None, None, 0))(index, wl, x))


class HerpinResult(NamedTuple):
    """Triplet ``outer | inner | outer``; thicknesses in metres."""

    d_outer: Array
    d_inner: Array
    residual: Array
    converged: Array


def _herpin_residual(params, data):
    n_outer, n_inner, k0, target_n, target_phase = data
    a, b = params["outer"], params["inner"]
    M = characteristic_matrix(jnp.stack([n_outer, n_inner, n_outer]).astype(complex), jnp.stack([a, b, a]), k0, 0.0, polarization="s")
    # E = n and Gamma = phi  <=>  M11 = cos(phi), i M12 = sin(phi) / n, i M21 = n sin(phi); free of square roots and branches
    c, s = jnp.cos(target_phase), jnp.sin(target_phase)
    return jnp.stack([jnp.real(M[0, 0]) - c, jnp.real(1j * M[0, 1]) * target_n - s, jnp.real(1j * M[1, 0]) / target_n - s])


def herpin_triplet(
    n_target, phase_target, wavelength0, *, outer, inner, n_starts: int = 16, max_steps: int = 60, tol: float | None = None
) -> HerpinResult:
    """Two lossless materials that act as one layer of index ``n_target`` and phase ``phase_target`` (radians) at normal incidence.

    ``outer`` and ``inner`` are indices or materials. Every index between the two is reachable; ``converged`` is ``False`` otherwise.
    """
    wl = jnp.asarray(wavelength0, float)
    n = [jnp.real(evaluate(m, wl)) if hasattr(m, "meta") else jnp.asarray(m, float) for m in (outer, inner)]
    half = [float(wl / (2 * x)) for x in n]
    start = {"outer": jnp.asarray(half[0] / 4), "inner": jnp.asarray(half[1] / 4)}
    specs = {"outer": Param(lower=0.0, upper=half[0], scale=half[0]), "inner": Param(lower=0.0, upper=half[1], scale=half[1])}
    space = make_space(start, specs)
    data = (n[0], n[1], 2 * jnp.pi / wl, jnp.asarray(n_target, float), jnp.asarray(phase_target, float))
    starts = random_starts(jax.random.key(0), specs, n_starts, space=space)
    found = multistart(levenberg_marquardt, _herpin_residual, starts, data, space=space, max_steps=max_steps).all.params
    left = jax.vmap(lambda p: jnp.max(jnp.abs(_herpin_residual(p, data))))(found)
    good = left < (1e3 * jnp.finfo(left.dtype).eps if tol is None else tol)
    # several pairs solve the equations; the thinnest one stays close to the wanted layer over the widest band
    rank = jnp.where(good, 2 * found["outer"] + found["inner"], jnp.inf)
    i = jnp.where(good.any(), jnp.argmin(rank), jnp.argmin(left))
    return HerpinResult(found["outer"][i], found["inner"][i], left[i], good[i])


def qw_stopband_halfwidth(n_high, n_low) -> Array:
    """Half-width of the stop band of an infinite quarter-wave stack in ``g = wavelength0 / wavelength``."""
    a, b = jnp.asarray(n_high), jnp.asarray(n_low)
    return 2 / np.pi * jnp.arcsin(jnp.abs(a - b) / (a + b))


def qw_edges(wavelength0, n_high, n_low, *, order: int = 1) -> tuple[Array, Array]:
    """Short and long wavelength edge of the stop band at ``wavelength0``, for layers of ``order`` quarter waves (odd)."""
    if order % 2 != 1:
        raise ValueError(f"order must be odd, got {order}: layers of half waves have no stop band")
    g = qw_stopband_halfwidth(n_high, n_low) / order
    return wavelength0 / (1 + g), wavelength0 / (1 - g)

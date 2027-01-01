"""Closed-form absorption profile and its exact depth integrals (no sampling in ``z``)."""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..stack import Stack
from .waves import absorption_form, over_polarization, solve_waves

__all__ = [
    "AbsorptionCoefficients",
    "absorption_coefficients",
    "evaluate_absorption",
    "integrate_absorption",
    "integrate_absorption_weighted",
    "safe_g",
]


class AbsorptionCoefficients(NamedTuple):
    """``a(u) = c_forward e^(-kappa2 u) + c_backward e^(-kappa2 (d-u)) + Re(c_cross e^(i beta2 (u - d/2)))``.

    ``a`` is the absorbed fraction of the incident power per metre and ``u`` the depth from the top of the layer.
    """

    c_forward: Array  # (n_angles, n_wl, N) real
    c_backward: Array
    c_cross: Array  # complex
    kappa2: Array  # twice the decay constant, 1/m
    beta2: Array  # twice the propagation constant, 1/m
    thickness: Array  # (N,) metres


def safe_g(x) -> Array:
    """``(1 - exp(-x)) / x`` with value 1 and slope -1/2 at 0."""
    small = jnp.abs(x) < 1e-4
    safe = jnp.where(small, 1, x)
    return jnp.where(small, 1 - x / 2 + x * x / 6, -jnp.expm1(-safe) / safe)


def coefficients_from_waves(w, thickness, pol) -> AbsorptionCoefficients:
    form = absorption_form(w, thickness, pol)
    return AbsorptionCoefficients(*form, jnp.asarray(thickness))


@partial(jax.jit, static_argnames=("polarization", "paired", "chunk_size"))
def absorption_coefficients(stack: Stack, wavelengths, angles=None, *, xi=None, polarization="s", paired=False, chunk_size=None):
    """Five numbers per layer that describe ``a(u)`` exactly. ``"both"`` gives a ``PolPair``.

    ``"u"`` is refused: average the integrals of s and p, not their coefficients. In incoherent layers the profile is
    the fringe average of the two beams.
    """

    def one(pol):
        w = solve_waves(stack, wavelengths, angles, xi=xi, polarization=pol, paired=paired, chunk_size=chunk_size)
        return coefficients_from_waves(w, stack.thickness, pol)

    return over_polarization(one, polarization, average=False)


def _pick(c: AbsorptionCoefficients, layer):
    layer = jnp.asarray(layer)
    fields = [jnp.take(x, layer, axis=-1) for x in c[:-1]]
    return (*fields, jnp.take(c.thickness, layer))


def evaluate_absorption(coeffs: AbsorptionCoefficients, layer_index, z_local) -> Array:
    """``a`` in 1/m at depths ``z_local (n_z,)`` measured from the top of the layers ``layer_index (n_z,)``.

    ``layer_index`` counts finite layers from 0. Result ``(..., n_z)``.
    """
    f, g, x, kappa2, beta2, d = _pick(coeffs, layer_index)
    u = jnp.asarray(z_local)
    phase = beta2 * (u - d / 2)
    wave = jnp.real(x) * jnp.cos(phase) - jnp.imag(x) * jnp.sin(phase)
    return f * jnp.exp(-kappa2 * u) + g * jnp.exp(-kappa2 * (d - u)) + wave


def integrate_absorption(coeffs: AbsorptionCoefficients, layer=None, z_start=0.0, z_stop=None) -> Array:
    """Exact absorbed fraction of the incident power between two depths of a layer.

    ``layer`` is an int or an int array (``None``: all layers). ``z_stop=None`` means the bottom of the layer.
    """
    layer = jnp.arange(coeffs.thickness.shape[0]) if layer is None else layer
    f, g, x, kappa2, beta2, d = _pick(coeffs, layer)
    z1 = jnp.asarray(z_start)
    z2 = d if z_stop is None else jnp.asarray(z_stop)
    dz = z2 - z1
    beams = (f * jnp.exp(-kappa2 * z1) + g * jnp.exp(-kappa2 * (d - z2))) * dz * safe_g(kappa2 * dz)
    phase = beta2 * (z1 + z2 - d) / 2
    wave = jnp.real(x) * jnp.cos(phase) - jnp.imag(x) * jnp.sin(phase)
    return beams + wave * dz * jnp.sinc(beta2 * dz / (2 * jnp.pi))


def integrate_absorption_weighted(coeffs: AbsorptionCoefficients, layer: int, weight: Callable[[Array], Array], *, nodes: int = 32) -> Array:
    """``int_0^d a(u) weight(u) du`` for a smooth ``weight`` by Gauss-Legendre quadrature with ``nodes`` points.

    Use enough nodes for the fringes: about 4 per half wave in the layer.
    """
    x, w = np.polynomial.legendre.leggauss(nodes)
    d = coeffs.thickness[layer]
    u = d * jnp.asarray((x + 1) / 2, coeffs.kappa2.dtype)
    a = evaluate_absorption(coeffs, jnp.full(nodes, layer), u)
    return jnp.sum(a * weight(u) * jnp.asarray(w / 2, coeffs.kappa2.dtype), axis=-1) * d

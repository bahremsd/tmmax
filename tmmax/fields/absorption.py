"""Exact absorption of every layer, for coherent and partly coherent stacks."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..stack import Stack
from .analytic import coefficients_from_waves, integrate_absorption
from .waves import layer_flags, over_polarization, solve_waves

__all__ = ["LayerAbsorption", "flux_z", "layer_absorption", "superstrate_absorption"]


class LayerAbsorption(NamedTuple):
    """Power balance of a stack: ``R + T + A.sum(-1) = 1`` for a lossless incidence medium."""

    R: Array  # (n_angles, n_wl)
    T: Array
    A: Array  # (n_angles, n_wl, N) absorbed fraction of the incident power per layer
    power_entering: Array  # (n_angles, n_wl) net power through the first interface


def flux_z(Ef, Eb, q, nk, *, polarization: str) -> Array:
    """Unnormalised Poynting flux of the forward and backward amplitudes at one plane."""
    total, diff = Ef + Eb, Ef - Eb
    if polarization == "s":
        return jnp.real(q * jnp.conj(total) * diff)
    return jnp.real(nk * jnp.conj(q / nk) * total * jnp.conj(diff))


def _balance(w, stack, pol) -> LayerAbsorption:
    A = integrate_absorption(coefficients_from_waves(w, stack.thickness, pol))
    if w.A_inc is not None:  # exact energy balance in incoherent layers, including their interface terms
        A = jnp.where(jnp.asarray(layer_flags(stack)), w.A_inc, A)
    return LayerAbsorption(w.R, w.T, A, w.power_entering)


@partial(jax.jit, static_argnames=("polarization", "paired", "chunk_size"))
def layer_absorption(stack: Stack, wavelengths, angles=None, *, xi=None, polarization="s", paired=False, chunk_size=None):
    """Fraction of the incident power absorbed in every layer.

    Same arguments as ``tmmax.spectrum``. Works for any pattern of incoherent layers. ``"both"`` gives a ``PolPair`` and
    ``"u"`` the mean of s and p. The absorption comes from the closed-form depth integral of each layer, so weak
    absorption keeps its precision in float32 and lossless layers give exactly 0. A gain layer gives ``A < 0``.
    """

    def one(pol):
        w = solve_waves(stack, wavelengths, angles, xi=xi, polarization=pol, paired=paired, chunk_size=chunk_size)
        return _balance(w, stack, pol)

    return over_polarization(one, polarization)


@partial(jax.jit, static_argnames=("polarization", "n_orders"))
def superstrate_absorption(stack: Stack, wavelengths, angles=None, *, xi=None, polarization="s", n_orders=None):
    """``layer_absorption`` for exactly one thick incoherent layer (glass), with an optional number of round trips.

    With a finite ``n_orders`` the powers of the dropped round trips are missing from ``R + T + A``.
    """
    if sum(stack.incoherent) != 1:
        raise ValueError(f"superstrate_absorption needs exactly one incoherent layer, got {sum(stack.incoherent)}")

    def one(pol):
        return _balance(solve_waves(stack, wavelengths, angles, xi=xi, polarization=pol, n_orders=n_orders), stack, pol)

    return over_polarization(one, polarization)

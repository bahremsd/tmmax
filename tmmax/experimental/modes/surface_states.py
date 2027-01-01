"""Tamm plasmons, Bloch surface waves and attenuated total reflection."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from ...api import Stack
from ...core.halfstack import half_stacks
from ...materials import resolve_nk
from .solver import ModeSet, find_modes

__all__ = ["atr_absorbance", "atr_penetration_depth", "bsw_scan", "tamm_condition", "tamm_phase"]


def _round_trip(stack, wavelength, layer, xi, polarization):
    wl = jnp.asarray(wavelength, jnp.result_type(float))
    nk = resolve_nk(stack.materials, stack.layout, wl[None])[0]
    h = half_stacks(nk, stack.thickness, wl, jnp.asarray([xi], wl.dtype), layer, polarization=polarization)
    return (h.r_up * h.r_down * jnp.exp(4j * jnp.pi / wl * h.q * stack.thickness[layer]))[0]


def tamm_condition(stack: Stack, wavelength, *, layer: int, xi=0.0, polarization: str = "s") -> Array:
    """``1 - r_up r_down exp(2 i k0 q d)`` inside ``layer``: small where a state is bound there, for example between a metal and a mirror."""
    return 1 - _round_trip(stack, wavelength, layer, xi, polarization)


def tamm_phase(stack: Stack, wavelength, *, layer: int, xi=0.0, polarization: str = "s") -> Array:
    """Phase of the round trip in ``layer``, between -pi and pi. Its zero is the wavelength of the state (use ``tmmax.roots.bisect_scan``)."""
    return jnp.angle(_round_trip(stack, wavelength, layer, xi, polarization))


def bsw_scan(
    stack: Stack, wavelength, layer: int, thicknesses, *, xi_min, xi_max, polarization: str = "s", sheet=(1, 1), max_modes: int = 4
) -> ModeSet:
    """Modes for several thicknesses of one layer, for example the last layer of a mirror; fields ``(n_thicknesses, max_modes)``."""

    def one(d):
        s = stack.with_thickness(stack.thickness.at[layer].set(d))
        return find_modes(s, wavelength, xi_min=xi_min, xi_max=xi_max, polarization=polarization, sheet=sheet, max_modes=max_modes)

    return jax.lax.map(one, jnp.asarray(thicknesses, stack.thickness.dtype))


def atr_absorbance(R, *, floor=1e-12) -> Array:
    """``-log10(R)``."""
    return -jnp.log10(jnp.maximum(jnp.asarray(R), floor))


def atr_penetration_depth(wavelength, n_crystal, n_sample, theta) -> Array:
    """Depth in metres where the evanescent field has fallen to ``1/e``; NaN below the critical angle."""
    excess = (n_crystal * jnp.sin(theta)) ** 2 - jnp.asarray(n_sample) ** 2
    return jnp.where(excess > 0, wavelength / (2 * jnp.pi * jnp.sqrt(jnp.where(excess > 0, excess, 1))), jnp.nan)

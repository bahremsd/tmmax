"""Filters that are used warmer, or in moister air, than they were made.

A film is held by its substrate: it follows the substrate in the plane and takes up the difference in thickness,
``eps_z = [a_f + 2 nu / (1 - nu) (a_f - a_s)] dT``. Its index comes from the temperature data of the material (``ThermoOptic`` and the others).
Porous films take up water; the vacuum of the chamber empties their pores.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import Stack
from ..materials import at_temperature, nk
from ..materials.mixtures import mixture

__all__ = [
    "EnvState",
    "PorousFilm",
    "ThermalFilmProps",
    "aging_fill",
    "apply_environment",
    "center_wavelength_shift",
    "fill_state",
    "thermal_stack",
    "thermal_strain_z",
    "vacuum_to_air",
]


class ThermalFilmProps(NamedTuple):
    """Expansion of the films, one entry per material slot of the stack."""

    alpha: Any  # (n_materials,) 1/K
    poisson: Any  # (n_materials,)


def thermal_strain_z(props: ThermalFilmProps, material_ids, alpha_substrate, delta_T) -> Array:
    """Relative change of the thickness of every layer, ``(N,)``."""
    a, nu = jnp.asarray(props.alpha)[material_ids], jnp.asarray(props.poisson)[material_ids]
    return (a + 2 * nu / (1 - nu) * (a - alpha_substrate)) * delta_T


def thermal_stack(stack: Stack, props: ThermalFilmProps, *, alpha_substrate, delta_T, temperature_K=None) -> Stack:
    """The stack ``delta_T`` above the temperature at which its thicknesses are stated. Pure.

    The index changes only for materials with temperature data, and only when the new ``temperature_K`` is given.
    """
    strain = thermal_strain_z(props, stack.layout[1:-1], alpha_substrate, delta_T)
    out = stack.with_thickness(stack.thickness * (1 + strain))
    return out if temperature_K is None else at_temperature(out, temperature_K)


def center_wavelength_shift(spectrum_fn, wavelength, T0, *, feature="peak") -> Array:
    """``d lambda / dT`` in m/K of a peak (or of an edge at its present level) near ``wavelength``.

    ``spectrum_fn(wavelength, T)`` returns one number. The formula follows from the implicit function: ``-S_lT / S_ll`` for a peak and
    ``-S_T / S_l`` for an edge. Give the position of the peak accurately.
    """
    wl, T = jnp.asarray(wavelength, float), jnp.asarray(T0, float)
    scale = wl  # derivatives per relative wavelength keep float32 in range
    S = lambda u, t: spectrum_fn(scale * u, t)
    one = jnp.ones_like(wl)
    if feature == "edge":
        return -jax.grad(S, 1)(one, T) / jax.grad(S, 0)(one, T) * scale
    if feature != "peak":
        raise ValueError(f"feature must be 'peak' or 'edge', got {feature!r}")
    slope = jax.grad(S, 0)
    return -jax.grad(slope, 1)(one, T) / jax.grad(slope, 0)(one, T) * scale


@partial(jax.tree_util.register_dataclass, data_fields=["solid", "packing_density", "fill_fraction", "fluid"], meta_fields=["model"])
@dataclasses.dataclass(frozen=True, eq=False)
class PorousFilm:
    """A film with the solid fraction ``packing_density`` whose pores hold ``fluid`` up to ``fill_fraction``.

    ``model="linear"`` averages the index by volume; any mixture model of ``tmmax.materials.mixture`` can be named instead.
    """

    solid: Any
    packing_density: Any
    fill_fraction: Any = 0.0
    fluid: Any = 1.333
    model: str = "linear"


@nk.register
def _(m: PorousFilm, wavelength_m):
    wl = jnp.asarray(wavelength_m)
    p, f = m.packing_density, m.fill_fraction
    if m.model == "linear":
        value = lambda x: nk(x, wl) if hasattr(x, "meta") or dataclasses.is_dataclass(x) else x
        return p * value(m.solid) + (1 - p) * (f * value(m.fluid) + (1 - f)) + 0j * wl
    weights = [p, (1 - p) * f, (1 - p) * (1 - f)]
    return nk(mixture([m.solid, m.fluid, 1.0], weights, model=m.model), wl)


def fill_state(stack: Stack, fill) -> Stack:
    """Set the water content of every :class:`PorousFilm` of the stack. Pure."""
    return stack.with_materials([dataclasses.replace(m, fill_fraction=fill) if isinstance(m, PorousFilm) else m for m in stack.materials])


def aging_fill(t, f_inf, tau) -> Array:
    """Water content after the time ``t`` in air: ``f_inf (1 - exp(-t / tau))``."""
    return f_inf * -jnp.expm1(-jnp.asarray(t) / tau)


def vacuum_to_air(stack: Stack, f_air=1.0) -> tuple[Stack, Stack]:
    """The stack in the chamber (empty pores) and in use. Monitor with the first one, specify the second one."""
    return fill_state(stack, 0.0), fill_state(stack, f_air)


class EnvState(NamedTuple):
    """State of the environment of a filter: temperature change, temperature and filling of the pores."""

    delta_T: Any = 0.0
    temperature_K: Any = None
    fill_fraction: Any = None


def apply_environment(stack: Stack, state: EnvState, *, props: ThermalFilmProps | None = None, alpha_substrate=0.0) -> Stack:
    """Temperature and moisture together. Without ``props`` the thicknesses stay."""
    if state.fill_fraction is not None:
        stack = fill_state(stack, state.fill_fraction)
    if props is None:
        n = len(stack.materials)
        props = ThermalFilmProps(np.zeros(n), np.zeros(n))
        alpha_substrate = 0.0
    return thermal_stack(stack, props, alpha_substrate=alpha_substrate, delta_T=state.delta_T, temperature_K=state.temperature_K)

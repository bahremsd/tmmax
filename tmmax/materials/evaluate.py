"""Pure evaluation of materials: ``nk(material, wavelength_m)`` and ``resolve_nk``."""

from __future__ import annotations

import functools

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .types import Constant, Gridded, Tabulated

__all__ = ["in_range", "is_material", "nk", "resolve_nk", "tabulate_materials"]


@functools.singledispatch
def nk(material, wavelength_m: ArrayLike) -> Array:
    """Complex refractive index ``n + i k`` at ``wavelength_m`` (metres), same shape as the wavelength.

    Pure: works under ``jit``, ``vmap`` and ``grad``. Dispatch on the material type happens at trace
    time; add a type with ``nk.register``.
    """
    known = sorted(cls.__name__ for cls in nk.registry if cls is not object)
    raise TypeError(f"{type(material).__name__} is not a material; expected one of {', '.join(known)}")


def is_material(x) -> bool:
    """``True`` when ``nk`` has a rule for the type of ``x``."""
    return nk.dispatch(type(x)) is not nk.registry[object]


@nk.register
def _(material: Constant, wavelength_m):
    wl = jnp.asarray(wavelength_m)
    value = jnp.add(material.n, jnp.multiply(1j, material.k))
    return jnp.broadcast_to(value.astype(jnp.result_type(wl, value)), wl.shape)


def _outside(wl, table):
    return (wl < table[0]) | (wl > table[-1])


@nk.register
def _(material: Tabulated, wavelength_m):
    wl = jnp.asarray(wavelength_m)
    xp = material.wavelength_m
    plain = material.interp == "linear" and material.space == "wavelength" and not material.log_k
    if not plain or material.extrapolation == "linear":
        from .interp import interpolate_table

        return interpolate_table(material, wl)
    value = jnp.add(jnp.interp(wl, xp, material.n), jnp.multiply(1j, jnp.interp(wl, xp, material.k)))
    if material.extrapolation == "clamp":
        return value
    if material.extrapolation == "nan":
        return jnp.where(_outside(wl, xp), jnp.nan, value)
    raise ValueError(f"unknown extrapolation {material.extrapolation!r}; use 'clamp', 'linear' or 'nan'")


@nk.register
def _(material: Gridded, wavelength_m):
    wl = jnp.asarray(wavelength_m)
    if wl.shape != material.n.shape:
        raise ValueError(f"this stack was tabulated on a grid of {material.n.shape[0]} points; got wavelengths of shape {wl.shape}")
    return jnp.add(material.n, jnp.multiply(1j, material.k))


@functools.singledispatch
def in_range(material, wavelength_m: ArrayLike) -> Array:
    """``True`` where the material data really covers ``wavelength_m`` (no clamping, no extrapolation)."""
    wl = jnp.asarray(wavelength_m)
    meta = getattr(material, "meta", None)
    if meta is None:
        return jnp.ones(wl.shape, bool)
    return (wl >= meta.wl_min_m) & (wl <= meta.wl_max_m)


@in_range.register
def _(material: Tabulated, wavelength_m):
    return ~_outside(jnp.asarray(wavelength_m), material.wavelength_m)


@in_range.register
def _(material: Gridded, wavelength_m):
    return material.in_range


def resolve_nk(materials: tuple, layout: Array, wavelengths: Array) -> Array:
    """Index of every medium, ``(n_wl, N+2)``.

    Each unique material is evaluated once and gathered by ``layout (N+2,)``, so ``layout`` is data
    and a material used in several layers has one shared gradient.
    """
    unique = jnp.stack([nk(m, wavelengths) for m in materials])
    return unique[jnp.asarray(layout)].T


def tabulate_materials(materials: tuple, wavelengths: ArrayLike) -> tuple[Gridded, ...]:
    """Evaluate every material once on the grid ``wavelengths (n_wl,)``."""
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    values = [(nk(m, wl), in_range(m, wl)) for m in materials]
    return tuple(Gridded(wl, z.real, z.imag, ok) for z, ok in values)

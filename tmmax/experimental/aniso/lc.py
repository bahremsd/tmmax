"""Liquid crystals: from a director profile to the slices of :func:`aniso_rt`.

``twist`` is the azimuth of the director from ``x`` and ``tilt`` its angle out of the plane of the layer, in radians. A right-handed helix turns from ``x``
to ``y`` along ``+z``; at normal incidence it reflects right-handed light (P. G. de Gennes, J. Prost, The Physics of Liquid Crystals, ch. 6).
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from .tensors import uniaxial_eps, unit_vector

__all__ = [
    "cholesteric_band",
    "cholesteric_slices",
    "director_slices",
    "director_to_eps",
    "director_vector",
    "plan_cholesteric",
    "twisted_nematic_slices",
]


def director_vector(twist, tilt) -> Array:
    """``(cos tilt cos twist, cos tilt sin twist, sin tilt)``."""
    return unit_vector(jnp.pi / 2 - jnp.asarray(tilt), twist)


def director_to_eps(n_o, n_e, twist, tilt=0.0) -> Array:
    """Permittivity tensor of a liquid crystal with this director."""
    return uniaxial_eps(n_o, n_e, theta=jnp.pi / 2 - jnp.asarray(tilt), phi=twist)


def director_slices(n_o, n_e, twist, tilt, thickness) -> tuple[Array, Array]:
    """Slices of equal thickness: ``eps (..., N, 3, 3)`` and ``d (N,)``. ``twist`` and ``tilt`` are ``(N,)``; indices may be ``(n_wl,)``."""
    twist, tilt = jnp.broadcast_arrays(jnp.asarray(twist), jnp.asarray(tilt))
    o, e = (jnp.asarray(n)[..., None] for n in (n_o, n_e))
    return director_to_eps(o, e, twist, tilt), jnp.full(twist.shape, thickness / twist.shape[-1])


def _middles(n):
    return (jnp.arange(n) + 0.5) / n


def cholesteric_slices(n_o, n_e, *, pitch, thickness, n_slices: int, handedness: str = "right", tilt=0.0, phase0=0.0) -> tuple[Array, Array]:
    """Helix with a full turn per ``pitch``. ``n_slices`` is static; :func:`plan_cholesteric` proposes a number."""
    if handedness not in ("right", "left"):
        raise ValueError(f"handedness must be 'right' or 'left', got {handedness!r}")
    turn = 2 * jnp.pi * thickness / pitch * (1 if handedness == "right" else -1)
    return director_slices(n_o, n_e, phase0 + turn * _middles(n_slices), tilt, thickness)


def twisted_nematic_slices(n_o, n_e, *, thickness, total_twist, pretilt=0.0, n_slices: int, phase0=0.0) -> tuple[Array, Array]:
    """Cell without voltage: linear twist, constant tilt."""
    return director_slices(n_o, n_e, phase0 + total_twist * _middles(n_slices), pretilt, thickness)


def plan_cholesteric(thickness, pitch, slices_per_pitch: int = 32) -> int:
    """Number of slices for a given number of slices per pitch (host side)."""
    return max(1, round(float(thickness) / float(pitch) * slices_per_pitch))


def cholesteric_band(n_o, n_e, pitch) -> tuple[Array, Array]:
    """Edges ``(n_o p, n_e p)`` of the reflection band at normal incidence."""
    return jnp.asarray(n_o) * pitch, jnp.asarray(n_e) * pitch

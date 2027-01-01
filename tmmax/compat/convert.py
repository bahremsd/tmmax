"""Convert core results to the conventions of Byrnes' ``tmm`` (used by the compat shim only).

Our ``b`` is the backward wave at the BOTTOM of a layer; Byrnes' ``w`` is the one at the TOP.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..core import CoreResult

__all__ = ["to_byrnes_kz_th", "to_byrnes_vw"]


def to_byrnes_vw(result: CoreResult, thickness, wavelength) -> Array:
    """``vw_list`` as ``(..., N+2, 2)``: columns ``v`` (forward) and ``w`` (backward), per medium.

    ``result`` needs ``outputs`` with ``"rt"`` and ``"amplitudes"``. ``wavelength`` broadcasts against the
    leading axes of the result. Row 0 is ``[1, r]`` as in our convention; Byrnes leaves that row zero in
    ``vw_list`` and reports ``r`` separately.
    """
    layers = result.layers
    k0 = 2 * jnp.pi / jnp.asarray(wavelength)
    e = jnp.exp(1j * k0[..., None] * layers.q[..., 1:-1] * jnp.asarray(thickness))
    r, t = result.r[..., None], result.t[..., None]
    v = jnp.concatenate([jnp.ones_like(r), layers.v, t], axis=-1)  # type: ignore[list-item]
    w = jnp.concatenate([r, layers.b * e, jnp.zeros_like(t)], axis=-1)
    return jnp.stack([v, w], axis=-1)


def to_byrnes_kz_th(result: CoreResult, nk, wavelength) -> tuple[Array, Array]:
    """``(kz_list, th_list)``; interior signs may differ from Byrnes, whose choice there is arbitrary."""
    q = result.layers.q
    kz = 2 * jnp.pi * q / jnp.asarray(wavelength)[..., None]
    return kz, jnp.arccos(q / nk)

"""Reflection and transmission of the two halves of a stack, seen from inside one of its layers."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from .coherent import coherent

__all__ = ["HalfStacks", "half_stacks"]


class HalfStacks(NamedTuple):
    """Fields ``(n_xi,)``; amplitudes for light that starts in the layer."""

    r_up: Array  # at the top interface of the layer
    r_down: Array  # at its bottom interface
    T_up: Array  # power into the top medium; only meaningful where the layer lets light propagate
    T_down: Array
    q: Array  # normal wavevector in the layer, over k0


def half_stacks(nk, thickness, wavelength, xi, layer: int, *, polarization: str) -> HalfStacks:
    """``nk (N+2,)``, ``xi (n_xi,)`` real; ``layer`` counts the layers from 0 and is static. Evanescent ``xi`` is allowed."""
    nk, d, wl = jnp.asarray(nk), jnp.asarray(thickness), jnp.asarray(wavelength)[None]
    grid = jnp.asarray(xi)[:, None]
    m = layer + 1
    up = coherent(nk[None, m::-1], d[:layer][::-1], wl, grid, polarization=polarization)
    down = coherent(nk[None, m:], d[layer + 1 :], wl, grid, polarization=polarization)
    eps = nk[m] ** 2
    q = jnp.sqrt((eps - jnp.asarray(xi) ** 2).astype(jnp.result_type(nk, 1j)))
    return HalfStacks(up.r[:, 0], down.r[:, 0], up.T[:, 0], down.T[:, 0], jnp.where(jnp.imag(q) < 0, -q, q))  # type: ignore[index, union-attr]

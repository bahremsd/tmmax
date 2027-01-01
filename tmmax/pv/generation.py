"""Carrier generation rate ``G(z)`` under a light source."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..core.batch import check_chunk_size
from ..fields import absorption_coefficients, evaluate_absorption
from ..stack import Stack
from .photocurrent import photon_weights

__all__ = ["Generation", "generation_rate"]


class Generation(NamedTuple):
    """Absorbed photons per volume and time (one electron-hole pair per photon)."""

    z: Array  # (n_z,) metres from the first interface
    layer_index: Array  # (n_z,) int32, counted from 0 among the inner layers
    rate: Array  # (n_angles, n_z) m^-3 s^-1


@partial(jax.jit, static_argnames=("polarization", "chunk_size", "remat"))
def _rate(stack, wl, w, angles, index, u, polarization, chunk_size, remat):
    pols = ("s", "p") if polarization in ("u", "unpolarized") else (polarization,)

    def chunk(wl, w):
        total = 0.0
        for pol in pols:
            c = absorption_coefficients(stack, wl, angles, polarization=pol)
            total = total + jnp.einsum("awz,w->az", evaluate_absorption(c, index, u), w) / len(pols)
        return total

    n = wl.shape[0]
    if chunk_size >= n:
        return chunk(wl, w)
    pad = -n % chunk_size  # repeat the last wavelength with weight 0
    wl = jnp.concatenate([wl, jnp.repeat(wl[-1:], pad)]).reshape(-1, chunk_size)
    w = jnp.concatenate([w, jnp.zeros(pad, w.dtype)]).reshape(-1, chunk_size)
    chunk = jax.checkpoint(chunk) if remat else chunk
    first = jnp.zeros(jax.eval_shape(chunk, wl[0], w[0]).shape, w.dtype)
    return jax.lax.scan(lambda total, x: (total + chunk(*x), None), first, (wl, w))[0]


def generation_rate(
    stack: Stack,
    wavelengths,
    angles=None,
    *,
    polarization="u",
    spectrum=None,
    layers=None,
    points_per_layer=50,
    sampling="uniform",
    z=None,
    chunk_size: int = 64,
    remat: bool = False,
) -> Generation:
    """Generation rate from the exact absorption profile, summed over the spectrum.

    Arguments
    ---------
    layers:
        Only these inner layers (counted from 0); ``None`` means all.
    points_per_layer, sampling:
        ``"uniform"`` points with both faces, or ``"gauss"`` nodes for accurate integrals.
    z:
        Instead: any depth mesh in metres inside the stack, for example the nodes of a device simulator.
    chunk_size:
        Wavelengths per step; bounds the memory. ``remat=True`` also bounds it in the backward pass.
    """
    check_chunk_size(chunk_size)
    grid = np.atleast_1d(np.asarray(wavelengths))  # concrete also when the stack is traced
    wl = jnp.asarray(grid)
    n = stack.n_layers
    dtype = stack.thickness.dtype
    top = jnp.concatenate([jnp.zeros(1, dtype), jnp.cumsum(stack.thickness)])
    if z is None:
        chosen = range(n) if layers is None else tuple(layers)
        if sampling not in ("uniform", "gauss"):
            raise ValueError(f"sampling must be 'uniform' or 'gauss', got {sampling!r}")
        m = points_per_layer
        x = np.linspace(0, 1, m) if sampling == "uniform" else (np.polynomial.legendre.leggauss(m)[0] + 1) / 2
        index = jnp.asarray(np.repeat(np.array(chosen, int), m), jnp.int32)
        u = stack.thickness[index] * jnp.asarray(np.tile(x, len(chosen)), dtype)
        depth = top[index] + u
    else:
        depth = jnp.asarray(z, dtype)
        index = jnp.clip(jnp.searchsorted(top, depth, side="right") - 1, 0, n - 1).astype(jnp.int32)
        u = depth - top[index]
    w = photon_weights(grid, spectrum, dtype=dtype)
    return Generation(depth, index, _rate(stack, wl, w, angles, index, u, polarization, chunk_size, remat))

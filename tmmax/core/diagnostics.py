"""Numbers that tell when a result needs a second look. Arrays only; nothing here warns or raises."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

__all__ = ["Diagnostics", "point_diagnostics"]


class Diagnostics(NamedTuple):
    """One point of the kernel; the public ``tmmax.diagnostics`` adds leading axes ``(n_angles, n_wl)``."""

    ambiguous_branch: Array  # (N+2,) total reflection into a gain half-space: the outgoing wave is a convention
    evanescent: Array  # (N+2,) the wave decays in this medium
    evanescent_incidence: Array  # () xi > n0: R and T are undefined
    gain_halfspace: Array  # ()
    lossy_incidence: Array  # () R, T and A do not add up to 1 there
    out_of_range: Array  # (N+2,) the material table ends before this wavelength
    opaque_layer: Array  # (N,) the light that passes is below the smallest number of the dtype
    max_im_phase: Array  # () largest Im(k0 q d)
    energy_residual: Array  # () |1 - R - T| of a lossless stack, otherwise 0
    incoherent_loop_gain: Array  # () round-trip factor of the worst incoherent layer; 1 or more means that it lases


def point_diagnostics(nk, q, xi, k0, thickness, R, T, *, in_range=None, loop=None) -> Diagnostics:
    """Diagnostics of one ``(wavelength, xi)`` point from the arrays of the kernel. Pure."""
    eps = nk * nk
    size = 100 * jnp.finfo(q.dtype).eps * jnp.abs(eps)
    q2 = jnp.real(eps - xi * xi)
    evanescent = q2 < 0
    outer = jnp.zeros(nk.shape[-1], bool).at[0].set(True).at[-1].set(True)
    loss = 2 * k0 * thickness * jnp.imag(q[1:-1])
    lossless = jnp.all(jnp.abs(jnp.imag(eps)) <= size) & ~evanescent[0]
    residual = jnp.abs(1 - R - T)
    return Diagnostics(
        outer & evanescent & (jnp.imag(eps) < 0),
        evanescent,
        evanescent[0],
        jnp.any(outer & (jnp.imag(eps) < -size)),
        jnp.imag(eps[0]) > size[0],
        jnp.zeros(nk.shape[-1], bool) if in_range is None else ~in_range,
        loss > -jnp.log(jnp.finfo(q.dtype).tiny),
        jnp.max(loss / 2, initial=0),
        jnp.where(lossless, residual, 0),
        jnp.zeros_like(residual) if loop is None else jnp.max(loop, initial=0),
    )

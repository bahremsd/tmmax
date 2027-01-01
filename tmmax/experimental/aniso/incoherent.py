"""Thick anisotropic layers whose multiple reflections do not interfere, as Mueller matrices.

``"thickness_average"`` averages coherent results over a small window of the thickness. ``"mueller_series"`` adds the powers of the round trips in closed
form; it keeps the phase between the two waves of the crystal (its retardance) and needs one incoherent layer.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .halfspace import HalfSpaceModes, IsotropicHalfSpace, general_halfspace, isotropic_halfspace
from .outputs import mueller_rt
from .smatrix import interface_block, layer_block, reference_modes, star_product
from .solver import _per_wavelength, aniso_rt_point
from .tensors import rotate_eps, rotation_matrix

__all__ = ["MuellerRT", "aniso_rt_incoherent", "thickness_window"]


class MuellerRT(NamedTuple):
    """Matrices ``(n_angles, n_wl, 4, 4)``, not normalized: ``M[0, 0]`` is the power for unpolarized light."""

    M_R: Array
    M_T: Array


def thickness_window(n_mean, wavelength, theta=0.0, *, n_periods: int = 1) -> Array:
    """Width of the window that holds ``n_periods`` fringes of a layer of index ``n_mean`` (light from air at ``theta``)."""
    return n_periods * wavelength / (2 * jnp.sqrt(jnp.asarray(n_mean) ** 2 - jnp.sin(theta) ** 2))


def _average(eps, d, top, bottom, wl, xi, layers, n_avg, window):
    # a rank-1 lattice covers the windows of several layers with few points
    steps = np.array([1 if j == 0 else round(n_avg * ((np.sqrt(5) - 1) / 2) ** j) | 1 for j in range(len(layers))])
    shifts = (np.arange(n_avg)[:, None] * steps % n_avg + 0.5) / n_avg - 0.5

    def one(s):
        x = d.at[jnp.array(layers)].add(s * window)
        rt = aniso_rt_point(eps, x, top, bottom, wl, xi)
        return mueller_rt(rt), mueller_rt(rt, mode="transmission")

    R, T = jax.lax.map(one, jnp.asarray(shifts, d.dtype))
    return jnp.mean(R, 0), jnp.mean(T, 0)


def _group(eps, d, k0, xi, top, bottom):
    W, _ = reference_modes(xi)
    total = interface_block(W, bottom.W)
    for j in reversed(range(eps.shape[0])):
        total = star_product(layer_block(eps[j], xi, d[j], k0), total)
    return star_product(interface_block(top.W, W), total)


def _square(J):
    """``J (x) J*``: what a Jones matrix does to the four products ``E_a E_b*``."""
    return jnp.einsum("ij,kl->ikjl", J, jnp.conj(J)).reshape(4, 4)


def _series(eps, d, top, bottom, wl, xi, layer):
    k0 = 2 * jnp.pi / wl
    slab = general_halfspace(eps[layer], xi)
    # an isotropic slab, or an optic axis along the ray, has equal modes: use s and p there
    plain = isotropic_halfspace(jnp.sqrt(eps[layer, 1, 1]), xi)
    slab = jax.tree.map(lambda a, b: jnp.where(slab.flags[0], a, b), plain, slab)
    above, below = _group(eps[:layer], d[:layer], k0, xi, top, slab), _group(eps[layer + 1 :], d[layer + 1 :], k0, xi, slab, bottom)
    down, up = jnp.diag(jnp.exp(1j * k0 * d[layer] * slab.q[:2])), jnp.diag(jnp.exp(-1j * k0 * d[layer] * slab.q[2:]))
    r_a, t_a, rb_a, tb_a = (_square(x) for x in above)
    r_b, t_b = _square(up @ below[0] @ down), _square(below[1] @ down)
    inside = jnp.linalg.solve(jnp.eye(4) - rb_a @ r_b, t_a)
    return _mueller(r_a + tb_a @ r_b @ inside, top, top), _mueller(t_b @ inside, top, bottom)


_TO_STOKES = np.array([[1, 0, 0, 1], [-1, 0, 0, 1], [0, 1, 1, 0], [0, -1j, 1j, 0]])  # from (ss*, sp*, ps*, pp*) with Q > 0 for p


def _mueller(K, top: HalfSpaceModes, out: HalfSpaceModes, s34_sign: int = -1):
    """Mueller matrix from ``K = <J (x) J*>`` between isotropic media, with the power flows of the waves."""
    root = lambda s: jnp.kron(jnp.sqrt(jnp.abs(s)), jnp.sqrt(jnp.abs(s)))
    K = root(out.Sz[:2])[:, None] * K / root(top.Sz[:2])
    A = jnp.asarray(_TO_STOKES)
    M = jnp.real(A @ K @ (jnp.conj(A.T) / 2))
    flip = jnp.array([1, 1, 1, -s34_sign])
    return M * flip[:, None] * flip


@partial(jax.jit, static_argnames=("incoherent_layers", "method", "n_avg"))
def aniso_rt_incoherent(
    eps_layers,
    d,
    n_in,
    exit_medium,
    wavelengths,
    angles=None,
    *,
    xi=None,
    incoherent_layers: tuple[int, ...],
    method: str = "mueller_series",
    n_avg: int = 32,
    window=None,
    sample_azimuth=0.0,
) -> MuellerRT:
    """Like :func:`aniso_rt`, but the layers ``incoherent_layers`` (counted from 0) are thicker than the coherence length.

    Both outer media are isotropic. ``window`` in metres (``"thickness_average"``) defaults to one fringe, :func:`thickness_window`.
    """
    eps = jnp.asarray(eps_layers) + 0j
    wl = jnp.asarray(wavelengths, jnp.real(eps).dtype)
    d = jnp.asarray(d, wl.dtype)
    n_wl = wl.shape[0]
    turn = rotation_matrix(jnp.asarray(sample_azimuth, wl.dtype), 0.0, 0.0).astype(wl.dtype)
    eps = jnp.broadcast_to(rotate_eps(eps, turn), (n_wl,) + eps.shape[-3:])
    top, bottom = _per_wavelength(n_in, n_wl), _per_wavelength(exit_medium, n_wl)
    if not (isinstance(top, IsotropicHalfSpace) and isinstance(bottom, IsotropicHalfSpace)):
        raise ValueError("both outer media must be isotropic")
    grid = (
        jnp.real(top.n) * jnp.sin(jnp.asarray(angles, wl.dtype))[:, None]
        if xi is None
        else jnp.broadcast_to(jnp.asarray(xi)[:, None], (len(xi), n_wl))
    )
    layers = tuple(incoherent_layers)
    if method == "mueller_series" and len(layers) != 1:
        raise ValueError("'mueller_series' takes exactly one incoherent layer; use 'thickness_average'")
    if method not in ("mueller_series", "thickness_average"):
        raise ValueError(f"method must be 'mueller_series' or 'thickness_average', got {method!r}")

    def point(e, a, b, w, x):
        if method == "mueller_series":
            return MuellerRT(*_series(e, d, isotropic_halfspace(a.n, x), isotropic_halfspace(b.n, x), w, x, layers[0]))
        mean = jnp.real(jnp.trace(e[jnp.array(layers)], axis1=-2, axis2=-1)) / 3
        width = w / (2 * jnp.sqrt(jnp.maximum(mean - x * x, 1e-3))) if window is None else jnp.broadcast_to(window, (len(layers),))
        return MuellerRT(*_average(e, d, a, b, w, x, layers, n_avg, width))

    return jax.vmap(jax.vmap(point), (None, None, None, None, 0))(eps, top, bottom, wl, grid)

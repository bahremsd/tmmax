"""Reflection and transmission of anisotropic stacks as Jones matrices."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from .berreman import propagator
from .chiral import MagnetoElectric
from .halfspace import AnisotropicHalfSpace, HalfSpaceModes, IsotropicHalfSpace, halfspace_modes, transmittance_total
from .smatrix import interface_block, layer_block, reference_modes, star_product
from .tensors import rotate_eps, rotation_matrix

__all__ = ["JonesRT", "aniso_rt", "aniso_rt_point", "check_berreman_stack"]


class JonesRT(NamedTuple):
    """Matrices ``(..., 2, 2)`` in the basis (s, p) with the indices ``[out, in]``.

    ``R`` and ``T`` are powers. ``T_total (..., 2)`` is the transmitted power per input channel; it differs from ``T.sum(-2)`` only if the exit medium
    absorbs or both transmitted waves are evanescent.
    """

    r: Array
    t: Array
    R: Array
    T: Array
    T_total: Array


def _transfer(eps, d, top, bottom, k0, xi, kinds, me):
    kinds = ("general",) * eps.shape[0] if kinds is None else tuple(kinds)
    v = bottom.W[:, :2]
    if set(kinds) == {"general"} and eps.shape[0]:
        P = jax.vmap(lambda e, x, m: propagator(e, xi, -x, k0, **m))(eps, d, me)
        v, _ = lax.scan(lambda v, p: (p @ v, None), v.astype(jnp.result_type(v, P)), P, reverse=True)
    else:
        for j in reversed(range(eps.shape[0])):
            extra = {name: m[j] for name, m in me.items()}
            v = propagator(eps[j], xi, -d[j], k0, kind=kinds[j], **extra) @ v
    G = jnp.linalg.solve(top.W, v)
    t = jnp.linalg.inv(G[:2])
    return G[2:] @ t, t


def _smatrix(eps, d, top, bottom, k0, xi, me, remat):
    W, _ = reference_modes(xi)
    total = interface_block(W, bottom.W)

    def step(below, layer):
        e, x, m = layer
        return star_product(layer_block(e, xi, x, k0, **m), below), None

    total, _ = lax.scan(jax.checkpoint(step) if remat else step, total, (eps, d, me), reverse=True)
    r, t, _, _ = star_product(interface_block(top.W, W), total)
    return r, t


def aniso_rt_point(
    eps_layers,
    d,
    n_in,
    exit_medium,
    wavelength,
    xi,
    *,
    layer_kinds=None,
    method: str = "smatrix",
    me: MagnetoElectric | None = None,
    remat: bool = False,
) -> JonesRT:
    """One wavelength and one in-plane wavevector ``xi = n sin(theta)``. ``eps_layers (N, 3, 3)``, ``d (N,)``.

    ``method="smatrix"`` is stable for every thickness. ``"transfer"`` multiplies Berreman propagators; it is faster, and wrong for thick absorbing layers.
    ``layer_kinds`` (``"transfer"`` only) names layers whose tensor is ``"isotropic"`` or ``"diagonal"``.
    """
    eps = jnp.asarray(eps_layers) + 0j
    d = jnp.asarray(d, jnp.real(eps).dtype)
    k0 = 2 * jnp.pi / wavelength
    top, bottom = halfspace_modes(n_in, xi), halfspace_modes(exit_medium, xi)
    terms = {} if me is None else {k: jnp.asarray(v) + 0j for k, v in me._asdict().items() if v is not None}
    if method == "smatrix":
        r, t = _smatrix(eps, d, top, bottom, k0, xi, terms, remat)
    elif method == "transfer":
        r, t = _transfer(eps, d, top, bottom, k0, xi, layer_kinds, terms)
    else:
        raise ValueError(f"method must be 'smatrix' or 'transfer', got {method!r}")
    square = lambda x: jnp.real(x) ** 2 + jnp.imag(x) ** 2
    R = square(r) * (-top.Sz[2:, None]) / top.Sz[:2]
    return JonesRT(r, t, R, square(t) * bottom.Sz[:2, None] / top.Sz[:2], transmittance_total(t, top, bottom))


def _per_wavelength(medium, n_wl):
    """Give every leaf of a half-space the wavelength axis."""
    if isinstance(medium, AnisotropicHalfSpace):
        eps = jnp.broadcast_to(medium.eps, (n_wl, 3, 3))
        rest = (None if x is None else jnp.broadcast_to(x, (n_wl,)) for x in medium[1:])
        return AnisotropicHalfSpace(eps, *rest)
    if isinstance(medium, HalfSpaceModes):
        raise TypeError("aniso_rt takes a medium, not its modes; use aniso_rt_point")
    n = medium.n if isinstance(medium, IsotropicHalfSpace) else medium
    return IsotropicHalfSpace(jnp.broadcast_to(jnp.asarray(n) + 0j, (n_wl,)))


@partial(jax.jit, static_argnames=("layer_kinds", "method", "remat"))
def aniso_rt(
    eps_layers,
    d,
    n_in,
    exit_medium,
    wavelengths,
    angles=None,
    *,
    xi=None,
    sample_azimuth=0.0,
    layer_kinds=None,
    method: str = "smatrix",
    me: MagnetoElectric | None = None,
    remat: bool = False,
) -> JonesRT:
    """Jones matrices ``(n_angles, n_wl, 2, 2)`` of a stack.

    ``eps_layers`` is ``(n_wl, N, 3, 3)`` or ``(N, 3, 3)`` (no dispersion), ``d (N,)`` in metres, ``n_in`` the index of the first medium (isotropic) and
    ``exit_medium`` an index, an ``IsotropicHalfSpace`` or an ``AnisotropicHalfSpace``. ``sample_azimuth`` turns the sample about ``z``. ``me`` adds
    magnetic and chiral terms, each ``(N, 3, 3)`` or ``(n_wl, N, 3, 3)``.
    """
    eps = jnp.asarray(eps_layers) + 0j
    wl = jnp.asarray(wavelengths, jnp.real(eps).dtype)
    n_wl = wl.shape[0]
    turn = rotation_matrix(jnp.asarray(sample_azimuth, wl.dtype), 0.0, 0.0).astype(wl.dtype)
    spread = lambda x: jnp.broadcast_to(rotate_eps(jnp.asarray(x) + 0j, turn), (n_wl, eps.shape[-3], 3, 3))
    eps = spread(eps)
    me = None if me is None else MagnetoElectric(*(None if x is None else spread(x) for x in me))
    top, bottom = _per_wavelength(n_in, n_wl), _per_wavelength(exit_medium, n_wl)
    if isinstance(bottom, AnisotropicHalfSpace):
        bottom = bottom._replace(eps=rotate_eps(bottom.eps + 0j, turn))
    if xi is None:
        if isinstance(top, AnisotropicHalfSpace):
            raise ValueError("an anisotropic first medium needs xi instead of angles")
        # an angle has no meaning in an absorbing medium, except 0
        grid = jnp.real(top.n) * jnp.sin(jnp.asarray(angles, wl.dtype))[:, None]
    else:
        grid = jnp.broadcast_to(jnp.asarray(xi)[:, None], (len(xi), n_wl))
    f = lambda e, a, b, w, x, m: aniso_rt_point(e, d, a, b, w, x, layer_kinds=layer_kinds, method=method, me=m, remat=remat)
    return jax.vmap(jax.vmap(f), (None, None, None, None, 0, None))(eps, top, bottom, wl, grid, me)


def check_berreman_stack(eps_layers, d, wavelengths, n_in=1.0) -> list[str]:
    """Warnings for :func:`aniso_rt` (host side)."""
    eps, d, wl = np.asarray(eps_layers), np.asarray(d), np.asarray(wavelengths)
    out = []
    if np.abs(np.imag(n_in)).max() > 1e-12:
        out.append("the first medium absorbs: give xi, because an angle has no meaning there")
    if (np.abs(eps[..., 2, 2]) < 1e-6).any():
        out.append("eps_zz is almost 0: Berreman's matrix diverges")
    loss = np.sqrt(np.abs(eps).max((-1, -2)) + 0j).real
    decay = 2 * np.pi / wl.min() * d * np.where(np.abs(np.imag(eps)).max((-1, -2)) > 1e-9, loss, 0)
    if decay.max(initial=0) > (15 if eps.dtype in (np.complex128, np.float64) else 5):
        out.append("a thick absorbing layer: use method='smatrix', the transfer method loses all digits")
    return out

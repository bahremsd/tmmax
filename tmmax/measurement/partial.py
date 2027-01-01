"""Partially coherent layers by averaging powers over the round-trip phase of a thick layer."""

from __future__ import annotations

import math
from functools import partial as _partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import spectrum
from ..core import normal_q
from ..materials import resolve_nk
from ..stack import Stack
from .quadrature import FWHM_PER_SIGMA, gauss_hermite, gauss_legendre, weighted_average

__all__ = [
    "PartialSpec",
    "phase_averaged_spectrum",
    "phase_nodes",
    "spread_from_bandwidth",
    "spread_from_roughness",
    "suggest_n_nodes",
]


class PartialSpec(NamedTuple):
    """One partially coherent layer (static). ``kind``: ``"uniform"`` window, ``"gaussian"``, or ``"periodic"`` (full fringe)."""

    layer: int
    n_nodes: int = 16
    kind: str = "uniform"


def phase_nodes(spec: PartialSpec) -> tuple[np.ndarray, np.ndarray]:
    """Phases for ``spread = 1`` and their weights, symmetric around 0."""
    n = spec.n_nodes
    if spec.kind == "uniform":
        return gauss_legendre(n, -0.5, 0.5)[0], gauss_legendre(n)[1]
    if spec.kind == "gaussian":
        return gauss_hermite(n)
    if spec.kind == "periodic":
        return (np.arange(n) + 0.5) / n - 0.5, np.full(n, 1 / n)
    raise ValueError(f"kind must be 'uniform', 'gaussian' or 'periodic', got {spec.kind!r}")


@_partial(jax.jit, static_argnames=("polarization", "partial", "chunk_size"))
def phase_averaged_spectrum(
    stack: Stack,
    wavelengths,
    angles=None,
    *,
    xi=None,
    polarization="s",
    partial: tuple[PartialSpec, ...],
    spread,
    chunk_size=None,
):
    """``R, T, A`` averaged over the round-trip phase ``2 k0 Re(q) d`` of the marked layers.

    ``spread (len(partial),)`` in radians is the full window for ``"uniform"`` and the standard deviation for ``"gaussian"``; ``2 pi``
    with ``"periodic"`` gives the incoherent limit and 0 the coherent one. It is traced, so it can be fitted. The phase is shifted
    through the layer thickness, which is exact for transparent layers; use ``incoherent=`` for a strongly absorbing one.
    ``r`` and ``t`` are ``None``.
    """
    if any(stack.incoherent):
        raise ValueError("phase averaging needs a coherent stack; drop the incoherent flags")
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    nk = resolve_nk(stack.materials, stack.layout, wl)
    if xi is None:
        theta = jnp.zeros(1, wl.dtype) if angles is None else jnp.atleast_1d(jnp.asarray(angles))
        x = nk[:, 0].real * jnp.sin(theta)[:, None]
    else:
        x = jnp.broadcast_to(jnp.atleast_1d(jnp.asarray(xi))[:, None], (jnp.size(xi), wl.size))
    q = jax.vmap(lambda row: normal_q(nk, row))(x).real  # (n_angles, n_wl, N+2)
    spread = jnp.broadcast_to(jnp.asarray(spread, wl.dtype), (len(partial),))
    grids = [phase_nodes(s) for s in partial]
    phases = np.stack([g.ravel() for g in np.meshgrid(*(g[0] for g in grids), indexing="ij")], -1)
    weights = np.prod(np.stack([g.ravel() for g in np.meshgrid(*(g[1] for g in grids), indexing="ij")], -1), -1)
    layers = np.array([s.layer for s in partial])
    scale = [2 * math.pi if s.kind == "periodic" else spread[i] for i, s in enumerate(partial)]
    psi = jnp.asarray(phases, wl.dtype) * jnp.stack([jnp.asarray(s, wl.dtype) for s in scale])  # (n_nodes, L)

    def one_point(wl_1, x_1, q_1):  # the shift depends on wavelength and angle
        shift = psi * wl_1 / (4 * jnp.pi * q_1[layers + 1])

        def solve(dz):
            shifted = stack.with_thickness(stack.thickness.at[layers].add(dz))
            out = spectrum(shifted, wl_1[None], xi=x_1[None], polarization=polarization)
            return jax.tree_util.tree_map(lambda a: a[0, 0], out)

        out = jax.vmap(solve)(shift) if chunk_size is None else jax.lax.map(solve, shift, batch_size=chunk_size)
        return weighted_average(out, weights)

    out = jax.vmap(jax.vmap(one_point, in_axes=(0, 0, 0)), in_axes=(None, 0, 0))(wl, x, q)
    drop = lambda s: s._replace(r=None, t=None)  # noqa: E731
    return type(out)(drop(out.s), drop(out.p)) if polarization == "both" else drop(out)


def spread_from_bandwidth(wavelength, fwhm, n_group, thickness, cos_theta=1.0) -> Array:
    """Standard deviation of the round-trip phase for a Gaussian line of width ``fwhm`` (metres): use ``kind="gaussian"``."""
    return 4 * jnp.pi * n_group * thickness * cos_theta * fwhm / FWHM_PER_SIGMA / jnp.asarray(wavelength) ** 2


def spread_from_roughness(wavelength, n, sigma_d, cos_theta=1.0) -> Array:
    """Standard deviation of the round-trip phase for a thickness spread ``sigma_d``."""
    return 4 * jnp.pi * n * cos_theta * sigma_d / jnp.asarray(wavelength)


def suggest_n_nodes(rho: float, tol: float = 1e-6) -> int:
    """Nodes needed when the round-trip amplitude of the layer is ``rho = |r1 r2| P`` (host side)."""
    if not 0 <= rho < 1:
        raise ValueError(f"rho must be in [0, 1), got {rho}")
    return max(4, math.ceil(math.log(tol) / math.log(rho))) if rho > 0 else 4

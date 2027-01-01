"""Ellipsometry of stacks with thick layers: backside light adds without interference and depolarizes.

The intensity algebra of ``tmmax.core.incoherent`` runs on three channels, ``|r_p|^2``, ``|r_s|^2`` and ``r_p conj(r_s)``. The
random phase of a thick layer is common to s and p, so it drops out of the third channel within one beam. With two or more thick
layers, rays that visit them in a different order are added as powers, as in every ray-based incoherent method.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from ..api import _incidence
from ..core.batch import map_points
from ..core.coherent import _solve_pol, power_flow
from ..core.incoherent import forward_rays, group_plan
from ..core.interfaces import fresnel_coefficients
from ..core.kz import normal_q
from ..materials import resolve_nk
from ..stack import Stack
from .quantities import NCS, PolarizedIntensities, degree_of_polarization, ncs_from_intensities

__all__ = ["IncoherentResult", "evaluate_incoherent", "incoherent_intensities"]


class IncoherentResult(NamedTuple):
    """Intensities, N, C, S and the degree of polarization, each ``(n_angles, n_wl)``."""

    intensities: PolarizedIntensities
    ncs: NCS
    P: Array


def _channels(p, s):
    return jnp.stack([p * jnp.conj(p), s * jnp.conj(s), p * jnp.conj(s)], axis=-1)


def _star(a, b):
    den = 1 - a[2] * b[0]
    ok = jnp.abs(den) > 0
    f = jnp.where(ok, 1 / jnp.where(ok, den, 1), 0)
    return a[0] + a[1] * a[3] * b[0] * f, a[1] * b[1] * f, b[2] + b[1] * b[3] * a[2] * f, a[3] * b[3] * f


def _point(nk, wl, xi, q0, d, fraction, flags, mode):
    k0 = 2 * jnp.pi / wl
    plan = group_plan(flags)
    q = forward_rays(normal_q(nk, xi, q0=q0), plan.incoherent)
    padded = jnp.concatenate([d, jnp.zeros_like(d[:1])])

    def group(media, layer):
        nk_g, q_g = nk[media], q[media]
        e = jnp.exp(1j * (k0 * padded[layer]) * q_g[1:-1])
        s, p = (_solve_pol(nk_g, q_g, k0, e, pol, frozenset({"rt", "back"}), fresnel_coefficients, None, False) for pol in "sp")
        return tuple(_channels(getattr(p, name), getattr(s, name)) for name in ("r", "t", "r_back", "t_back"))

    elements = jax.vmap(group)(jnp.asarray(plan.media), jnp.asarray(plan.layer))
    last = plan.media.shape[0] - 1
    elements = (elements[0].at[last].multiply(fraction), *elements[1:])
    P = jnp.exp(-2 * k0 * d[plan.incoherent] * jnp.imag(q)[plan.incoherent + 1])

    def join(a, x):
        P_i, b = x
        return _star((a[0], a[1] * P_i, a[2] * P_i * P_i, a[3] * P_i), b), None

    first, rest = (jax.tree_util.tree_map(lambda x: x[part], elements) for part in (0, slice(1, None)))
    total, _ = lax.scan(join, first, (P, rest))
    if mode == "reflection":
        x = total[0]
    else:
        fp, fs = (power_flow(nk[-1], q[-1], pol) / power_flow(nk[0], q[0], pol) for pol in "ps")
        x = total[1] * jnp.stack([fp, fs, jnp.sqrt(fp * fs)])
    return PolarizedIntensities(jnp.real(x[0]), jnp.real(x[1]), x[2])


@partial(jax.jit, static_argnames=("mode",))
def incoherent_intensities(stack: Stack, wavelengths, angles=None, *, xi=None, backside_fraction=1.0, mode="reflection") -> PolarizedIntensities:
    """Averaged ``R_pp``, ``R_ss`` and ``X_ps`` of a stack, with any pattern of thick layers.

    ``backside_fraction`` scales the light that returns from below the last thick layer: 1 for a polished back side, 0 for a
    roughened one. It is traced, so it can be fitted.
    """
    if mode not in ("reflection", "transmission"):
        raise ValueError(f"mode must be 'reflection' or 'transmission', got {mode!r}")
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    nk = resolve_nk(stack.materials, stack.layout, wl)
    x, q0 = _incidence(nk[:, 0], angles, xi)
    flags = stack.incoherent or (False,) * stack.n_layers
    fraction = backside_fraction if any(flags) else 1.0
    solve = lambda nk_, wl_, xi_, q0_, d_, f_: _point(nk_, wl_, xi_, q0_, d_, f_, flags, mode)  # noqa: E731
    return map_points(solve, nk, wl, x, q0, stack.thickness, jnp.asarray(fraction, wl.dtype))


def evaluate_incoherent(stack: Stack, wavelengths, angles=None, *, xi=None, backside_fraction=1.0, mode="reflection") -> IncoherentResult:
    """N, C, S and the degree of polarization ``P`` of a stack with thick layers."""
    x = incoherent_intensities(stack, wavelengths, angles, xi=xi, backside_fraction=backside_fraction, mode=mode)
    n = ncs_from_intensities(x)
    return IncoherentResult(x, n, degree_of_polarization(n))

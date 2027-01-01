"""Power of an electric dipole inside a layer, as a function of the in-plane wavevector.

``u = kx / k_emitter``: waves with ``u < 1`` travel in the emitter layer, the others are bound to the interfaces. With ``a = r exp(2 i k z)`` for the two
sides of the dipole the emitted power relative to an infinite medium is (K. A. Neyts, J. Opt. Soc. Am. A 15, 962 (1998))

    perpendicular: (3/2) Re int u^3 / l  (1 + a_p)(1 + b_p) / (1 - a_p b_p) du
    parallel:      (3/4) Re int [ u / l (1 + a_s)(1 + b_s) / (1 - a_s b_s) + u l (1 - a_p)(1 - b_p) / (1 - a_p b_p) ] du

with ``l = sqrt(1 - u^2)``. ``u = sin(x)`` and ``u = cosh(x)`` remove the singularity at ``u = 1``. The emitter layer must be lossless.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...api import Stack
from ...core.halfstack import half_stacks
from ...materials import resolve_nk

__all__ = ["DissipationSpectrum", "EmissionQuadrature", "Purcell", "dissipation_spectrum", "emission_quadrature", "purcell_factors"]


class EmissionQuadrature(NamedTuple):
    """Nodes ``u`` with weights of ``du / l`` (``l`` replaced by ``|l|``); ``segment`` numbers the intervals between the ``breaks``.

    Where guided modes can lie, ``u`` and ``weight`` are complex: the path makes a detour below the real axis. ``place`` is the real position of a node.
    """

    u: Array
    weight: Array
    prop: Array  # u < 1
    segment: Array
    place: Array


DETOUR = 0.3  # largest distance of the detour from the real axis, in the angle t of u = sin t or cosh t


def _path(lo, hi, phi, around: bool, xp=np):
    """Path ``t(phi)`` from ``lo`` to ``hi`` and ``dt / dphi``, for ``phi`` from 0 to pi; ``around`` makes a detour below the real axis.

    The poles of guided modes lie on the real axis or above it: below it the integrand is smooth, however narrow the modes are. At both ends ``t`` starts
    with ``phi^2``, which removes the square roots of the light lines.
    """
    half = (hi - lo) / 2
    t, slope = lo + half * (1 - xp.cos(phi)), half * xp.sin(phi)
    if not around:
        return t, slope
    height = xp.minimum(half, DETOUR)
    return t - 1j * height * xp.sin(phi) ** 2, slope - 1j * height * xp.sin(2 * phi)


def emission_quadrature(
    *, u_max: float = 60.0, breaks=(), n_per_panel: int = 24, n_panels: int = 160, detour_from: float | None = None
) -> EmissionQuadrature:
    """Composite Gauss-Legendre rule (host side). ``u_max`` must reach ``36 / (2 k z)`` for a dipole at the distance ``z`` from an interface.

    Intervals that start at ``detour_from`` or above it go around the guided modes. Give the larger light line of the two outer media (their index over the
    index of the emitter) and put it into ``breaks``. Without it all nodes are real, and a guided mode of low loss is a narrow peak between them.
    """
    cuts = sorted({0.0, 1.0, float(u_max), *(float(b) for b in breaks if 0 < b < u_max)})
    x, w = np.polynomial.legendre.leggauss(n_per_panel)
    out, inner = [], [(a, b) for a, b in zip(cuts, cuts[1:])]
    to = lambda u, prop: np.arcsin(min(u, 1.0)) if prop else np.arccosh(max(u, 1.0))
    total = sum(to(b, b <= 1) - to(a, b <= 1) for a, b in inner)
    for i, (a, b) in enumerate(inner):
        prop = b <= 1
        lo, hi = to(a, prop), to(b, prop)
        around = detour_from is not None and a >= detour_from * (1 - 1e-12)
        edges = np.linspace(0, np.pi, max(2, int(np.ceil(n_panels * (hi - lo) / total))) + 1)
        phi = ((edges[1:] + edges[:-1])[:, None] / 2 + (edges[1:] - edges[:-1])[:, None] / 2 * x).ravel()
        t, slope = _path(lo, hi, phi, around)
        weight = ((edges[1:] - edges[:-1])[:, None] / 2 * w).ravel() * slope
        wave = np.sin if prop else np.cosh
        out.append((wave(t), weight, np.full(t.size, prop), np.full(t.size, i), wave(t.real)))
    u, weight, prop, segment, place = (np.concatenate(v) for v in zip(*out))
    real = jnp.result_type(float)
    dtype = jnp.result_type(real, 1j) if np.iscomplexobj(u) else real
    return EmissionQuadrature(
        jnp.asarray(u, dtype), jnp.asarray(weight, dtype), jnp.asarray(prop), jnp.asarray(segment, jnp.int32), jnp.asarray(place, real)
    )


def _default_quadrature(nk, layer, u_max: float = 60.0) -> EmissionQuadrature:
    """Same rule for traced indices: breaks at the light lines of both outer media, a detour above the larger one, 16 panels per interval."""
    x, w = np.polynomial.legendre.leggauss(24)
    outer = jax.lax.stop_gradient(jnp.sort(jnp.real(nk[jnp.array([0, -1])]) / jnp.real(nk[layer + 1])))
    below, above = jnp.arcsin(jnp.clip(outer, 0, 1)), jnp.arccosh(jnp.clip(outer, 1, u_max))
    out = []
    for i, (lo, hi) in enumerate(
        [(0.0, below[0]), (below[0], below[1]), (below[1], jnp.pi / 2), (0.0, above[0]), (above[0], above[1]), (above[1], jnp.arccosh(u_max))]
    ):
        n = 64 if i == 5 else 16
        phi = jnp.pi * ((jnp.arange(n)[:, None] + (1 + jnp.asarray(x, outer.dtype)) / 2) / n).ravel()
        t, slope = _path(lo, hi, phi, i in (2, 5), jnp)
        weight = jnp.pi * jnp.tile(jnp.asarray(w, outer.dtype) / (2 * n), n) * slope
        wave = jnp.sin if i < 3 else jnp.cosh
        complex_ = jnp.result_type(outer.dtype, 1j)
        out.append((wave(t).astype(complex_), weight.astype(complex_), jnp.full(t.size, i < 3), jnp.full(t.size, i), wave(jnp.real(t))))
    return EmissionQuadrature(*(jnp.concatenate(v) for v in zip(*out)))


class DissipationSpectrum(NamedTuple):
    """Power per ``du / |l|``: multiply with ``EmissionQuadrature.weight`` and add up, or divide by ``|l|`` for the power per ``du``."""

    u: Array
    perp: Array
    par_s: Array
    par_p: Array


class _Cavity(NamedTuple):
    l2: Array  # 1 - u^2
    s: tuple  # (a, b, half stacks) for s
    p: tuple


def emitter_media(stack: Stack, wavelength):
    wl = jnp.asarray(wavelength, jnp.result_type(float))
    return resolve_nk(stack.materials, stack.layout, wl[None])[0], wl


def cavity(nk, d, wl, u, layer, z) -> _Cavity:
    """Round-trip factors ``a`` (upwards) and ``b`` (downwards) at the dipole, ``z`` above the lower interface of its layer."""
    n_e = jnp.real(nk[layer + 1])
    k = 2 * jnp.pi / wl
    parts = []
    for pol in "sp":
        h = half_stacks(nk, d, wl, n_e * u, layer, polarization=pol)
        parts.append((h.r_up * jnp.exp(2j * k * h.q * (d[layer] - z)), h.r_down * jnp.exp(2j * k * h.q * z), h))
    return _Cavity(1 - u * u, *parts)


def _spectrum(c: _Cavity, u, prop, weight=1.0) -> DissipationSpectrum:
    """Real powers, times ``weight``; for complex nodes only the sum over an interval has a meaning."""
    (a_s, b_s, _), (a_p, b_p, _) = c.s, c.p
    part = lambda x: jnp.where(prop, jnp.real(weight * x), jnp.imag(weight * x))  # du / l = dt for u = sin t and -i dt for u = cosh t
    free = jnp.where(prop, 1.0, 0.0)  # without interfaces a wave with u > 1 carries nothing: leave the 1 out, it costs digits
    plus = lambda a, b: free + (a + b + 2 * a * b) / (1 - a * b)  # (1 + a) (1 + b) / (1 - a b)
    minus = lambda a, b: free - (a + b - 2 * a * b) / (1 - a * b)
    perp = 1.5 * part(u**3 * plus(a_p, b_p))
    par_s = 0.75 * part(u * plus(a_s, b_s))
    par_p = 0.75 * part(u * c.l2 * minus(a_p, b_p))
    return DissipationSpectrum(u, perp, par_s, par_p)


@partial(jax.jit, static_argnames=("emitter_layer",))
def dissipation_spectrum(stack: Stack, wavelength, u, *, emitter_layer: int, z) -> DissipationSpectrum:
    """Spectrum at ``u (n_u,)`` for a dipole in the layer ``emitter_layer`` at the height ``z`` (metres) above its lower interface."""
    nk, wl = emitter_media(stack, wavelength)
    u = jnp.asarray(u, wl.dtype)
    return _spectrum(cavity(nk, stack.thickness, wl, u, emitter_layer, z), u, u < 1)


class Purcell(NamedTuple):
    """Emitted power over the power in an infinite medium: dipole perpendicular and parallel to the layers, and the isotropic average."""

    perp: Array
    par: Array
    iso: Array


@partial(jax.jit, static_argnames=("emitter_layer",))
def purcell_factors(stack: Stack, wavelength, *, emitter_layer: int, z, quadrature: EmissionQuadrature | None = None) -> Purcell:
    """Purcell factors. The default quadrature goes around guided modes and plasmons, so their width does not matter."""
    nk, wl = emitter_media(stack, wavelength)
    q = _default_quadrature(nk, emitter_layer) if quadrature is None else quadrature
    k = _spectrum(cavity(nk, stack.thickness, wl, q.u, emitter_layer, z), q.u, q.prop, q.weight)
    perp, par = jnp.sum(k.perp), jnp.sum(k.par_s + k.par_p)
    return Purcell(perp, par, (perp + 2 * par) / 3)

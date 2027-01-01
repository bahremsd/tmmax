"""Field profiles: ``|E(z)|^2``, field components, power flow and absorbed power per depth."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..stack import Stack
from .absorption import flux_z
from .waves import abs2, over_polarization, solve_waves

__all__ = ["FieldProfile", "field_profile", "resample_profile", "suggest_points_per_layer"]

_OUTPUTS = ("intensity", "poynting_z", "poynting_x", "absorption", "E")
_DEFAULT = ("intensity", "poynting_z", "absorption")


class FieldProfile(NamedTuple):
    """Fields along ``z``. Fields that were not requested are ``None``."""

    z: Array  # (n_z,) depth in metres, 0 at the first interface
    layer_index: Array  # (n_z,) 0 = incidence medium, 1..N = layers, N+1 = exit medium
    intensity: Array | None = None  # (n_angles, n_wl, n_z) |E|^2 / |E0|^2
    poynting_z: Array | None = None  # S_z / S_z of the incident light
    poynting_x: Array | None = None  # S_x / S_z of the incident light
    absorption: Array | None = None  # a(z) in 1/m
    E: Array | None = None  # (n_angles, n_wl, 3, n_z) complex Ex, Ey, Ez


def suggest_points_per_layer(thickness, n_max: float, wl_min: float, points_per_fringe: int = 10) -> tuple[int, ...]:
    """Points per layer that resolve the standing wave (host helper, returns a static tuple)."""
    fringe = wl_min / (2 * n_max)
    return tuple(int(max(3, np.ceil(points_per_fringe * float(d) / fringe) + 1)) for d in np.asarray(thickness))


def _evaluate(w, stack, media, u, pol, outputs):
    """All requested quantities at the points (medium index, local depth ``u``), ``(..., n_z)``."""
    n_layers = stack.n_layers
    d = jnp.concatenate([jnp.zeros(1, stack.thickness.dtype), stack.thickness, jnp.zeros(1, stack.thickness.dtype)])
    at = lambda x: jnp.take(x, media, axis=-1)  # noqa: E731
    n, q = at(w.nk), at(w.q)
    xi, k0, P0 = w.xi[..., None], w.k0[..., None], w.P0[..., None]
    below = media == n_layers + 1
    down = jnp.exp(1j * k0 * q * u)
    up = jnp.exp(1j * k0 * q * jnp.where(below, 0, at(d) - u))

    def ends(x, first, last):  # amplitudes of both half-spaces around the layer values
        full = jnp.concatenate([jnp.asarray(first)[..., None], x, jnp.asarray(last)[..., None]], axis=-1)
        return at(full)

    sums = {}
    beams = w.lit
    zero = jnp.zeros_like(w.P0) + 0j
    if w.r is not None:  # coherent: one beam, half-spaces included
        lit = beams[0]
        ones = jnp.ones_like(zero)
        beams = [(ends(lit.v, ones, w.t), ends(lit.b, w.r, zero), 1.0)]
    else:
        beams = [(ends(x.v, zero, zero), ends(x.b, zero, zero), ends(x.weight, zero.real, zero.real)) for x in beams]
    cos, sin = q / n, xi / n
    per_P0 = jnp.where(P0 > 0, 1 / jnp.where(P0 > 0, P0, 1), 0)
    for v, b, weight in beams:
        Ef, Eb = v * down, b * up
        if pol == "s":
            field = (Ef + Eb,)
            Sx = xi.real * abs2(Ef + Eb)
        else:
            field = ((Ef - Eb) * cos, -(Ef + Eb) * sin)
            Sx = xi.real * jnp.real(jnp.conj(n) / n) * abs2(Ef + Eb)
        intensity = sum(abs2(x) for x in field)
        new = {
            "intensity": weight * intensity,
            "poynting_z": weight * per_P0 * flux_z(Ef, Eb, q, n, polarization=pol),
            "poynting_x": weight * per_P0 * Sx,
        }
        sums = {k: sums.get(k, 0) + x for k, x in new.items()}
        if "E" in outputs:
            none = jnp.zeros_like(Ef)
            sums["E"] = jnp.stack([none, *field, none] if pol == "s" else [field[0], none, field[1]], axis=-2)
    if w.V is not None:
        sums = _add_incoherent(sums, w, ends, zero.real, u, at(d), n, q, xi, k0, P0, pol)
    sums["absorption"] = k0 * jnp.imag(n * n) * per_P0 * sums["intensity"]
    if w.r is None:  # nothing coherent to show in the half-spaces of a partly coherent stack
        inside = (media > 0) & (media <= n_layers)
        sums = {k: jnp.where(inside, x, jnp.nan) for k, x in sums.items()}
    return {k: sums[k] for k in outputs}


def _add_incoherent(sums, w, ends, zero, u, d, n, q, xi, k0, P0, pol):
    """Fringe-averaged beams of the incoherent layers."""
    alpha = 2 * k0 * jnp.imag(q)
    V = ends(w.V, zero, zero) * jnp.exp(-alpha * u)
    W = ends(w.W_bot, zero, zero) * jnp.exp(-alpha * (d - u))
    flow = jnp.real(q) if pol == "s" else jnp.real(n * n * jnp.conj(q)) / abs2(n)
    size = 1.0 if pol == "s" else (abs2(q) + abs2(xi)) / abs2(n)
    amplitude2 = (V + W) * P0 * jnp.where(flow > 0, 1 / jnp.where(flow > 0, flow, 1), 0)
    out = {k: sums.get(k, 0) for k in ("intensity", "poynting_z", "poynting_x")}
    out["intensity"] = out["intensity"] + amplitude2 * size
    out["poynting_z"] = out["poynting_z"] + V - W
    tilt = 1.0 if pol == "s" else jnp.real(jnp.conj(n) / n)
    out["poynting_x"] = out["poynting_x"] + xi.real * tilt * amplitude2 / P0
    return out


def _check(outputs, polarization, stack):
    unknown = set(outputs) - set(_OUTPUTS)
    if unknown:
        raise ValueError(f"unknown outputs {sorted(unknown)}; valid names are {_OUTPUTS}")
    if "E" in outputs:
        if polarization in ("u", "unpolarized"):
            raise ValueError("complex fields cannot be averaged; use polarization='s', 'p' or 'both' for 'E'")
        if any(stack.incoherent):
            raise ValueError("complex fields do not exist in a partly coherent stack")


def _points(stack, points_per_layer, sampling, ambient):
    """Static fractions of every layer plus the ambient points: ``(media, fraction, offset)``."""
    n = stack.n_layers
    counts = (points_per_layer,) * n if isinstance(points_per_layer, int) else tuple(points_per_layer)
    if len(counts) != n:
        raise ValueError(f"points_per_layer needs one number per layer ({n}), got {len(counts)}")
    if sampling not in ("uniform", "gauss"):
        raise ValueError(f"sampling must be 'uniform' or 'gauss', got {sampling!r}")
    above, below, m = ambient
    media, fraction, offset = [np.zeros(m, int)], [np.zeros(m)], [np.linspace(-above, 0, m)]
    for j, count in enumerate(counts):
        nodes = np.linspace(0, 1, count) if sampling == "uniform" else (np.polynomial.legendre.leggauss(count)[0] + 1) / 2
        media.append(np.full(count, j + 1))
        fraction.append(nodes)
        offset.append(np.zeros(count))
    media.append(np.full(m, n + 1))
    fraction.append(np.zeros(m))
    offset.append(np.linspace(0, below, m))
    return (np.concatenate(x) for x in (media, fraction, offset))


@partial(
    jax.jit,
    static_argnames=("polarization", "points_per_layer", "sampling", "ambient", "outputs", "chunk_size", "paired"),
)
def field_profile(
    stack: Stack,
    wavelengths,
    angles=None,
    *,
    xi=None,
    polarization="s",
    points_per_layer=50,
    sampling="uniform",
    ambient=(0.0, 0.0, 0),
    outputs=_DEFAULT,
    chunk_size=None,
    paired=False,
):
    """Fields and power flow at points inside every layer.

    Arguments
    ---------
    points_per_layer:
        Static int or one int per layer. Both faces of every layer are sampled, so an interface appears twice: the
        absorption (and, for p, ``|E|^2``) jumps there.
    sampling:
        ``"uniform"``, or ``"gauss"`` for Gauss-Legendre nodes.
    ambient:
        Static ``(depth above, depth below, points)`` in metres: also sample both half-spaces.
    outputs:
        Static tuple out of ``"intensity"``, ``"poynting_z"``, ``"poynting_x"``, ``"absorption"`` and ``"E"``.

    ``"both"`` gives a ``PolPair`` and ``"u"`` the mean of the power-like outputs. ``S_z``, ``S_x`` and ``a`` are relative
    to the incident power, ``|E|^2`` to the incident ``|E0|^2``. In incoherent layers the values are fringe averages, and the
    half-spaces of a partly coherent stack are NaN.
    """
    _check(outputs, polarization, stack)
    media, fraction, offset = _points(stack, points_per_layer, sampling, ambient)
    dtype = stack.thickness.dtype
    zero = jnp.zeros(1, dtype)
    d = jnp.concatenate([zero, stack.thickness, zero])
    top = jnp.concatenate([zero, zero, jnp.cumsum(stack.thickness)])
    index = jnp.asarray(media, jnp.int32)
    u = d[index] * jnp.asarray(fraction, dtype) + jnp.asarray(offset, dtype)

    def one(pol):
        w = solve_waves(stack, wavelengths, angles, xi=xi, polarization=pol, paired=paired, chunk_size=chunk_size)
        return FieldProfile(top[index] + u, index, **_evaluate(w, stack, index, u, pol, outputs))

    return over_polarization(one, polarization)


@partial(jax.jit, static_argnames=("polarization", "outputs", "chunk_size"))
def resample_profile(stack: Stack, wavelengths, z_grid, angles=None, *, xi=None, polarization="s", outputs=_DEFAULT, chunk_size=None):
    """The same fields on any depth grid ``z_grid (n_z,)`` in metres; ``z < 0`` is the incidence medium.

    A point exactly on an interface belongs to the layer below it.
    """
    _check(outputs, polarization, stack)
    z = jnp.asarray(z_grid)
    edges = jnp.concatenate([jnp.zeros(1, stack.thickness.dtype), jnp.cumsum(stack.thickness)])
    index = jnp.searchsorted(edges, z, side="right").astype(jnp.int32)
    top = jnp.concatenate([edges[:1], edges])
    u = z - top[index]

    def one(pol):
        w = solve_waves(stack, wavelengths, angles, xi=xi, polarization=pol, chunk_size=chunk_size)
        return FieldProfile(z, index, **_evaluate(w, stack, index, u, pol, outputs))

    return over_polarization(one, polarization)

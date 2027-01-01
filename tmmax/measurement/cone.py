"""Convergent, diffuse and Gaussian beams as weighted sums of plane waves.

A ray at polar angle ``theta`` and azimuth ``phi`` around a chief ray tilted by ``theta0`` hits the sample at
``cos(alpha) = cos(theta0) cos(theta) - sin(theta0) sin(theta) cos(phi)``. The detector adds powers.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import make_stack, spectrum
from ..stack import Stack
from .quadrature import gauss_legendre

__all__ = [
    "AngleQuadrature",
    "biconical",
    "cone_average",
    "cone_quadrature",
    "diffuse_quadrature",
    "gaussian_beam_quadrature",
    "half_angle_from_fnumber",
    "quad_angles",
]


class AngleQuadrature(NamedTuple):
    """Rays of a beam. ``sum(w_s) + sum(w_p)`` is 1, or less when the detector misses part of the cone."""

    xi: Array  # (n_nodes,) in-plane wavevector n0 sin(angle)
    w_s: Array  # (n_nodes,) weight of the s-polarized power
    w_p: Array


def half_angle_from_fnumber(N: float, *, convention: str = "paraxial") -> float:
    """Half-angle in radians of an f/N cone: ``"paraxial"`` = arctan(1/2N), ``"na"`` = arcsin(1/2N)."""
    if convention == "paraxial":
        return float(np.arctan(0.5 / N))
    if convention == "na":
        return float(np.arcsin(0.5 / N))
    raise ValueError(f"convention must be 'paraxial' or 'na', got {convention!r}")


def _rays(theta, weight, tilt, n_phi, polarization, azimuth, index):
    """Turn polar nodes into sample angles and s/p weights."""
    if tilt == 0 and polarization == "unpolarized":
        n_phi = 1
    phi = np.pi * (np.arange(n_phi) + 0.5) / n_phi  # trapezoid rule on the full circle, folded by mirror symmetry
    t, p = (x.ravel() for x in np.meshgrid(theta, phi, indexing="ij"))
    w = np.repeat(weight, n_phi) / n_phi
    chief = np.array([np.sin(tilt), 0, np.cos(tilt)])
    in_plane, across = np.array([np.cos(tilt), 0, -np.sin(tilt)]), np.array([0.0, 1, 0])

    def ray(sign):
        side = np.sin(t)[:, None] * (np.cos(p)[:, None] * in_plane + sign * np.sin(p)[:, None] * across)
        return np.cos(t)[:, None] * chief + side

    k = ray(1.0)
    if (k[:, 2] <= 0).any():
        raise ValueError("part of the cone comes from below the sample surface; reduce tilt or half_angle")
    sin_alpha = np.hypot(k[:, 0], k[:, 1])
    if polarization == "unpolarized":
        share = np.full(t.size, 0.5)
    elif polarization == "linear":
        field = np.sin(azimuth) * in_plane + np.cos(azimuth) * across  # azimuth 0 is s of the chief ray
        share = np.zeros(t.size)
        for sign in (1.0, -1.0):
            k = ray(sign)
            s = np.stack([k[:, 1], -k[:, 0], np.zeros(t.size)], -1)
            norm = np.linalg.norm(s, axis=-1, keepdims=True)
            s = np.where(norm > 0, s / np.where(norm > 0, norm, 1), across)
            e = field - (k @ field)[:, None] * k
            share += 0.5 * (e * s).sum(-1) ** 2 / (e * e).sum(-1)
    else:
        raise ValueError(f"polarization must be 'unpolarized' or 'linear', got {polarization!r}")
    dtype = jnp.result_type(float)
    return AngleQuadrature(*(jnp.asarray(x, dtype) for x in (index * sin_alpha, w * share, w * (1 - share))))


def cone_quadrature(
    half_angle: float,
    *,
    tilt: float = 0.0,
    n_theta: int = 16,
    n_phi: int = 16,
    weighting: str = "projected",
    polarization: str = "unpolarized",
    pol_azimuth: float = 0.0,
    collection_half_angle: float | None = None,
    medium_index: float = 1.0,
    cone_in: str = "medium",
) -> AngleQuadrature:
    """A uniformly filled cone. Angles in radians; host side.

    Arguments
    ---------
    weighting:
        ``"projected"``: projected solid angle ``cos(theta) sin(theta)``, a uniform source or a filled aplanatic pupil.
        ``"solid_angle"``: ``sin(theta)``.
    polarization, pol_azimuth:
        ``"unpolarized"``, or ``"linear"`` with the field at ``pol_azimuth`` from the s direction of the chief ray.
    collection_half_angle:
        The detector accepts only rays up to this angle around the chief ray; the lost power stays lost.
    medium_index, cone_in:
        Index of the incidence medium, and whether the cone angles are given there or in air (``"air"``) in front of a
        flat entrance face.
    """
    if not 0 < half_angle <= np.pi / 2:
        raise ValueError(f"half_angle must be in (0, pi/2] radians, got {half_angle:g}")
    if cone_in not in ("medium", "air"):
        raise ValueError(f"cone_in must be 'medium' or 'air', got {cone_in!r}")
    limit = half_angle if collection_half_angle is None else min(half_angle, collection_half_angle)
    if weighting == "projected":  # flat in sin^2(theta)
        x, w = gauss_legendre(n_theta, 0, np.sin(limit) ** 2)
        theta, w = np.arcsin(np.sqrt(x)), w / np.sin(half_angle) ** 2
    elif weighting == "solid_angle":  # flat in cos(theta)
        x, w = gauss_legendre(n_theta, np.cos(limit), 1)
        theta, w = np.arccos(x), w / (1 - np.cos(half_angle))
    else:
        raise ValueError(f"weighting must be 'projected' or 'solid_angle', got {weighting!r}")
    return _rays(theta, w, tilt, n_phi, polarization, pol_azimuth, 1.0 if cone_in == "air" else medium_index)


def diffuse_quadrature(n: int = 16, *, medium_index: float = 1.0) -> AngleQuadrature:
    """Lambertian light from the whole hemisphere: ``int_0^1 X(mu) 2 mu dmu`` with ``mu = cos(angle)``."""
    return cone_quadrature(np.pi / 2, n_theta=n, medium_index=medium_index)


def gaussian_beam_quadrature(
    waist: float, wavelength: float, *, tilt: float = 0.0, n_theta: int = 16, n_phi: int = 16, medium_index: float = 1.0
) -> AngleQuadrature:
    """Angular spectrum ``exp(-2 theta^2 / theta_d^2)`` of a Gaussian beam with ``theta_d = wavelength / (pi waist n)``.

    Exact for the total reflected or transmitted power. The spectrum is cut at 3 ``theta_d``.
    """
    spread = wavelength / (np.pi * waist * medium_index)
    theta, w = gauss_legendre(n_theta, 0, min(3 * spread, np.pi / 2 - 1e-6))
    w = w * np.sin(theta) * np.exp(-2 * (theta / spread) ** 2)
    return _rays(theta, w / w.sum(), tilt, n_phi, "unpolarized", 0.0, medium_index)


def quad_angles(quad: AngleQuadrature, n0: float = 1.0) -> Array:
    """Angles of incidence in radians in a medium of index ``n0`` (for display or the legacy ``tmm()``)."""
    return jnp.arcsin(quad.xi / n0)


@partial(jax.jit, static_argnames=("quantity", "chunk_size"))
def cone_average(stack: Stack, wavelengths, quad: AngleQuadrature, *, quantity: str = "T", chunk_size=None) -> Array:
    """``R``, ``T`` or ``A`` of a stack in a cone, ``(n_wl,)``. One solver call for all rays."""
    pair = spectrum(stack, wavelengths, xi=quad.xi, polarization="both", chunk_size=chunk_size)
    s, p = getattr(pair.s, quantity), getattr(pair.p, quantity)
    if quantity == "A":  # what the detector misses is not absorption
        return jnp.sum(quad.w_s[:, None] * s + quad.w_p[:, None] * p, 0) / jnp.sum(quad.w_s + quad.w_p)
    return quad.w_s.astype(s.dtype) @ s + quad.w_p.astype(p.dtype) @ p


def biconical(layers, thickness, wavelengths, quad: AngleQuadrature, *, quantity="T", incoherent=None) -> Array:
    """:func:`cone_average` from layer names (edge function)."""
    return cone_average(make_stack(layers, thickness, incoherent=incoherent), wavelengths, quad, quantity=quantity)

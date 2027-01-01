"""Mix the powers of s and p for a given state of polarization (isotropic stacks)."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..core import PolPair
from ..core.types import Spectrum

__all__ = ["degree_from_ratio", "mix_polpair", "partially_polarized", "polarization_weights", "unpolarized"]


def polarization_weights(*, degree=0.0, azimuth=0.0, stokes=None) -> tuple[Array, Array]:
    """``(w_s, w_p)``, adding up to 1.

    ``degree`` (0 to 1) is the degree of linear polarization and ``azimuth`` its angle from the s direction in radians. Or give a
    ``stokes`` vector ``(S0, S1, S2, S3)`` with ``S1 > 0`` along s; ``S2`` and ``S3`` do not change the total power.
    """
    if stokes is None:
        share = jnp.asarray(degree) * jnp.cos(2 * jnp.asarray(azimuth))
    else:
        stokes = jnp.asarray(stokes)
        share = stokes[..., 1] / stokes[..., 0]
    return 0.5 * (1 + share), 0.5 * (1 - share)


def _mix(xs, xp, weights, sensitivity):
    ws, wp = weights
    if sensitivity is not None:
        ws, wp = ws * sensitivity[0], wp * sensitivity[1]
        total = ws + wp
        ws, wp = ws / total, wp / total
    return ws * xs + wp * xp


def unpolarized(Xs, Xp) -> Array:
    """Mean of the powers of s and p."""
    return 0.5 * (Xs + Xp)


def partially_polarized(Xs, Xp, *, degree, azimuth, sensitivity=None) -> Array:
    """Power for a partially polarized beam. ``sensitivity = (g_s, g_p)`` are detector gains; the result is the ratio of the
    sample and reference signals."""
    return _mix(Xs, Xp, polarization_weights(degree=degree, azimuth=azimuth), sensitivity)


def mix_polpair(pair: PolPair, weights, *, sensitivity=None) -> Spectrum:
    """Mix ``R``, ``T`` and ``A`` of a ``PolPair[Spectrum]``; amplitudes cannot be mixed and become ``None``."""
    return Spectrum(*(_mix(getattr(pair.s, k), getattr(pair.p, k), weights, sensitivity) for k in ("R", "T", "A")))


def degree_from_ratio(i_s, i_p) -> Array:
    """Degree of polarization (azimuth 0) from the powers behind an analyser along s and p."""
    return (jnp.asarray(i_s) - i_p) / (jnp.asarray(i_s) + i_p)

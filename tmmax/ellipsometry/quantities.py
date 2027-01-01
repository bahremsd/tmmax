"""Psi, Delta, rho and N, C, S from the complex amplitudes of s and p (elementwise, any array layout)."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from .conventions import wrap_delta

__all__ = [
    "NCS",
    "PolarizedIntensities",
    "PsiDelta",
    "degree_of_polarization",
    "intensities",
    "ncs",
    "ncs_from_intensities",
    "psi_delta",
    "psi_delta_from_ncs",
    "psi_delta_from_rho",
    "rho",
    "rho_from_psi_delta",
]


class PsiDelta(NamedTuple):
    """Ellipsometric angles in radians."""

    psi: Array  # [0, pi/2]
    delta: Array


class NCS(NamedTuple):
    """``N = cos 2Psi``, ``C = sin 2Psi cos Delta``, ``S = sin 2Psi sin Delta``. Smooth everywhere: fit these."""

    N: Array
    C: Array
    S: Array


class PolarizedIntensities(NamedTuple):
    """Powers of p and s and their correlation. These are the quantities that may be averaged."""

    R_pp: Array  # <|r_p|^2>
    R_ss: Array  # <|r_s|^2>
    X_ps: Array  # <r_p conj(r_s)>, complex


def _amplitudes(pair, mode):
    if mode not in ("reflection", "transmission"):
        raise ValueError(f"mode must be 'reflection' or 'transmission', got {mode!r}")
    name = "r" if mode == "reflection" else "t"
    s, p = getattr(pair.s, name), getattr(pair.p, name)
    if s is None or p is None:
        raise ValueError("complex amplitudes are missing: solve a coherent stack with polarization='both'")
    return s, p


def _abs2(z):
    return jnp.real(z) ** 2 + jnp.imag(z) ** 2


def rho(pair, *, mode: str = "reflection") -> Array:
    """``r_p / r_s`` (or ``t_p / t_s``) of a ``PolPair``."""
    s, p = _amplitudes(pair, mode)
    return p / s


def intensities(pair, *, mode: str = "reflection") -> PolarizedIntensities:
    """``|r_p|^2``, ``|r_s|^2`` and ``r_p conj(r_s)`` of a coherent ``PolPair``."""
    s, p = _amplitudes(pair, mode)
    return PolarizedIntensities(_abs2(p), _abs2(s), p * jnp.conj(s))


def ncs_from_intensities(x: PolarizedIntensities) -> NCS:
    """N, C, S of (averaged) intensities; ``N^2 + C^2 + S^2`` is below 1 when the light is depolarized."""
    total = x.R_pp + x.R_ss
    return NCS((x.R_ss - x.R_pp) / total, 2 * jnp.real(x.X_ps) / total, -2 * jnp.imag(x.X_ps) / total)


def ncs(pair, *, mode: str = "reflection") -> NCS:
    """N, C, S of a coherent stack, without a division by ``r_s``."""
    return ncs_from_intensities(intensities(pair, mode=mode))


def degree_of_polarization(x: NCS) -> Array:
    """``sqrt(N^2 + C^2 + S^2)``: 1 for a coherent stack."""
    return jnp.sqrt(x.N**2 + x.C**2 + x.S**2)


def psi_delta(pair, *, mode: str = "reflection", delta_range: str = "0_2pi") -> PsiDelta:
    """Psi and Delta in radians. Their gradients are infinite or NaN at ``Psi = 0``; fit N, C, S instead."""
    s, p = _amplitudes(pair, mode)
    z = p * jnp.conj(s)
    return PsiDelta(jnp.arctan2(jnp.abs(p), jnp.abs(s)), wrap_delta(jnp.arctan2(-jnp.imag(z), jnp.real(z)), delta_range))


def psi_delta_from_ncs(x: NCS, *, delta_range: str = "0_2pi") -> PsiDelta:
    """Psi and Delta of N, C, S (also for partly depolarized light, where Psi uses the polarized part)."""
    across = jnp.sqrt(x.C**2 + x.S**2)
    return PsiDelta(0.5 * jnp.arctan2(across, x.N), wrap_delta(jnp.arctan2(x.S, x.C), delta_range))


def rho_from_psi_delta(psi, delta) -> Array:
    """``tan(Psi) exp(-i Delta)``."""
    return jnp.tan(psi) * jnp.exp(-1j * jnp.asarray(delta))


def psi_delta_from_rho(ratio, *, delta_range: str = "-pi_pi") -> PsiDelta:
    """Inverse of :func:`rho_from_psi_delta`."""
    ratio = jnp.asarray(ratio)
    return PsiDelta(jnp.arctan(jnp.abs(ratio)), wrap_delta(-jnp.angle(ratio), delta_range))

"""Infinite periodic stacks: ``cos(K L) = (M11 + M22) / 2`` with the characteristic matrix ``M`` of one period."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...api import Stack
from ...core.characteristic import characteristic_matrix
from ...materials import resolve_nk

__all__ = ["bloch_admittance", "bloch_phase", "half_trace", "in_gap", "omnidirectional_band", "period_matrix", "quarter_wave_stopband"]


def period_matrix(cell: Stack, wavelengths, xi, *, polarization: str = "s") -> Array:
    """``(n_xi, n_wl, 2, 2)`` for the layers of ``cell``; its outer media are not used."""
    if polarization not in ("s", "p"):
        raise ValueError(f"polarization must be 's' or 'p', got {polarization!r}")
    wl, x = jnp.atleast_1d(jnp.asarray(wavelengths)), jnp.atleast_1d(jnp.asarray(xi))
    index = resolve_nk(cell.materials, cell.layout, wl)[:, 1:-1]
    one = lambda n, w, s: characteristic_matrix(n, cell.thickness, 2 * jnp.pi / w, s, polarization=polarization)
    return jax.vmap(jax.vmap(one, (0, 0, None)), (None, None, 0))(index, wl, x)


def half_trace(cell: Stack, wavelengths, xi, *, polarization: str = "s") -> Array:
    """``(M11 + M22) / 2``, ``(n_xi, n_wl)`` complex; real for lossless cells."""
    M = period_matrix(cell, wavelengths, xi, polarization=polarization)
    return (M[..., 0, 0] + M[..., 1, 1]) / 2


def bloch_phase(cell: Stack, wavelengths, xi, *, polarization: str = "s") -> Array:
    """``K L`` with the real part between 0 and pi and the decay per period as the imaginary part (>= 0)."""
    phase = jnp.arccos(half_trace(cell, wavelengths, xi, polarization=polarization))
    return jnp.where(jnp.imag(phase) < 0, jnp.conj(phase), phase)


def in_gap(cell: Stack, wavelengths, xi, *, polarization: str = "s") -> Array:
    """``(n_xi, n_wl)`` bool: no wave travels through the infinite crystal (lossless cells)."""
    return jnp.abs(jnp.real(half_trace(cell, wavelengths, xi, polarization=polarization))) > 1


def omnidirectional_band(cell: Stack, wavelengths, n_incident, *, n_xi: int = 91) -> Array:
    """``(n_wl,)`` bool: s and p light from a medium of index ``n_incident`` is in a gap at every angle (J. N. Winn et al., Opt. Lett. 23, 1573 (1998))."""
    xi = jnp.linspace(0, 1, n_xi) * n_incident
    return jnp.all(in_gap(cell, wavelengths, xi, polarization="s") & in_gap(cell, wavelengths, xi, polarization="p"), 0)


def quarter_wave_stopband(n_high, n_low, wavelength0, *, order: int = 1) -> tuple[Array, Array]:
    """Short and long edge of the gap of odd ``order`` at normal incidence."""
    if order < 1 or order % 2 == 0:
        raise ValueError(f"a quarter-wave stack has gaps of odd order only, got {order}")
    half = 2 / np.pi * jnp.arcsin(jnp.abs(jnp.asarray(n_high) - n_low) / (jnp.asarray(n_high) + n_low))
    return wavelength0 / (order + half), wavelength0 / (order - half)


def bloch_admittance(cell: Stack, wavelengths, xi, *, polarization: str = "s") -> Array:
    """``H / E`` of the Bloch wave that decays (or travels) away from the start of the period. A uniform cell gives its own admittance."""
    M = period_matrix(cell, wavelengths, xi, polarization=polarization)
    phase = bloch_phase(cell, wavelengths, xi, polarization=polarization)
    value = lambda p: (jnp.exp(-1j * p) - M[..., 0, 0]) / M[..., 0, 1]
    Y = value(phase)
    forward = (jnp.imag(phase) > 1e-6) | (jnp.real(Y) >= 0)  # in a band: the root that carries power into the crystal
    return jnp.where(forward, Y, value(-phase))

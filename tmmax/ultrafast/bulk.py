"""Dispersion of plain plates and materials, from the material model itself."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..materials import nk
from .phase import PhaseDerivatives, derivative_tower
from .units import C_M_PER_FS, omega_to_wavelength, wavelength_to_omega

__all__ = ["BulkDispersion", "material_dispersion", "plate_phase"]


class BulkDispersion(NamedTuple):
    """Dispersion of a material, ``(n_wl,)`` arrays."""

    n: Array
    n_group: Array
    gvd_fs2_per_mm: Array
    tod_fs3_per_mm: Array


def _wavenumber(material, xi):
    """Real wavenumber along the normal in rad/m as a function of frequency."""

    def beta(omega):
        n = jnp.real(nk(material, omega_to_wavelength(omega)))
        return jnp.sqrt(n**2 - xi**2) * omega / C_M_PER_FS

    return beta


def material_dispersion(material, wavelength_m) -> BulkDispersion:
    """Index, group index, GVD and third-order dispersion. Needs a smooth material (a model or ``interp="cubic"``)."""
    omega = wavelength_to_omega(jnp.atleast_1d(jnp.asarray(wavelength_m)))
    b, b1, b2, b3 = jax.vmap(lambda w: jnp.stack(derivative_tower(_wavenumber(material, 0.0), w, 3)), out_axes=1)(omega)
    return BulkDispersion(b * C_M_PER_FS / omega, b1 * C_M_PER_FS, b2 * 1e-3, b3 * 1e-3)


def plate_phase(material, length_m, omega, *, angle_of_incidence=0.0, n_incidence=1.0, order: int = 3) -> PhaseDerivatives:
    """Phase derivatives of one pass through a plate, without its surfaces. ``omega (n_omega,)`` in rad/fs. Pure."""
    xi = n_incidence * jnp.sin(angle_of_incidence)
    omega = jnp.atleast_1d(jnp.asarray(omega))
    tower = jax.vmap(lambda w: jnp.stack(derivative_tower(_wavenumber(material, xi), w, order)), out_axes=1)(omega)
    phase, *rest = tower * length_m
    index = nk(material, omega_to_wavelength(omega))
    loss = jnp.imag(jnp.sqrt(index**2 - xi**2)) * omega / C_M_PER_FS * length_m
    rest += [None] * (4 - len(rest))
    return PhaseDerivatives(jnp.angle(jnp.exp(1j * phase)), *rest, jnp.exp(-2 * loss))

"""Pure helpers for light sources."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import units
from .types import SourceSpectrum

__all__ = [
    "interp_to",
    "photon_flux",
    "photon_flux_table",
    "scale_spectrum",
    "spectrum_from_arrays",
    "total_irradiance",
]

_WAVELENGTH = {"m": 1.0, "um": 1e-6, "nm": 1e-9}
_IRRADIANCE = {"W/m2/m": 1.0, "W/m2/um": 1e6, "W/m2/nm": 1e9}


def _pick(table, unit, what):
    if unit not in table:
        raise ValueError(f"{what} must be one of {sorted(table)}, got {unit!r}")
    return table[unit]


def spectrum_from_arrays(wavelength, irradiance, *, wavelength_unit="m", irradiance_unit="W/m2/m") -> SourceSpectrum:
    """Build a source from host arrays; checks that the table is finite, increasing and not negative."""
    x = np.asarray(wavelength, float) * _pick(_WAVELENGTH, wavelength_unit, "wavelength_unit")
    y = np.asarray(irradiance, float) * _pick(_IRRADIANCE, irradiance_unit, "irradiance_unit")
    if x.ndim != 1 or x.shape != y.shape or x.size < 2:
        raise ValueError(f"wavelength and irradiance must be 1-D with equal length >= 2; got {x.shape} and {y.shape}")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("the spectrum has non-finite values")
    if not np.all(np.diff(x) > 0):
        raise ValueError("wavelengths must be strictly increasing")
    if (y < 0).any():
        raise ValueError("irradiance must be >= 0")
    return SourceSpectrum(x, y)


def photon_flux_table(spectrum: SourceSpectrum) -> tuple:
    """``(wavelength, photon flux)`` on the native grid, in m^-2 s^-1 m^-1, for ``make_spectral_weights``."""
    wl, power = spectrum
    return wl, power * wl / (units.H_PLANCK * units.C_LIGHT)


def photon_flux(spectrum: SourceSpectrum, wavelength) -> Array:
    """Photons per area, time and wavelength interval; exactly 0 outside the table."""
    wl = jnp.asarray(wavelength)
    power = jnp.interp(wl, jnp.asarray(spectrum.wavelength), jnp.asarray(spectrum.irradiance), left=0.0, right=0.0)
    return power * (wl / (units.H_PLANCK * units.C_LIGHT))


def total_irradiance(spectrum: SourceSpectrum) -> Array:
    """Power per area in W/m^2 (trapezoid rule on the native grid)."""
    return jnp.trapezoid(jnp.asarray(spectrum.irradiance), jnp.asarray(spectrum.wavelength))


def scale_spectrum(spectrum: SourceSpectrum, total) -> SourceSpectrum:
    """The same shape with another total irradiance in W/m^2."""
    return SourceSpectrum(spectrum.wavelength, spectrum.irradiance * (total / total_irradiance(spectrum)))


def interp_to(spectrum: SourceSpectrum, wavelength) -> Array:
    """Irradiance on another grid, for plotting. Summing it on a coarse grid aliases the absorption lines;
    use ``make_spectral_weights`` for integrals."""
    x, y = map(jnp.asarray, spectrum)
    return jnp.interp(jnp.asarray(wavelength), x, y, left=0.0, right=0.0)

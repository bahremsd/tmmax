"""Single numbers for windows and glasses: visible, solar and UV averages. The weights are built once per grid (host side)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..io.color_tables import SpectralTable, load_illuminant, load_luminous_efficiency
from ..spectra import am15g, integrate, spectral_weights

__all__ = [
    "cie_damage_factor",
    "damage_weights",
    "luminous_reflectance",
    "luminous_transmittance",
    "photometric_weights",
    "solar_direct_absorptance",
    "solar_direct_reflectance",
    "solar_direct_transmittance",
    "solar_weights",
    "uv_transmittance",
    "uv_weights",
    "weighted_average",
]


def _normalised(wavelengths, table_wl, values, band, dtype):
    """Weights with sum 1 of ``values`` inside ``band``; raises if the grid misses part of the band."""
    x = np.asarray(wavelengths, float)
    lo, hi = max(band[0], table_wl[0]), min(band[1], table_wl[-1])
    if x[0] > lo * (1 + 1e-6) or x[-1] < hi * (1 - 1e-6):
        raise ValueError(f"the grid {x[0] * 1e9:.0f} to {x[-1] * 1e9:.0f} nm does not cover the band {lo * 1e9:.0f} to {hi * 1e9:.0f} nm")
    inner = (table_wl > lo) & (table_wl < hi)
    wl = np.concatenate([[lo], table_wl[inner], [hi]])
    w = spectral_weights(x, (wl, np.interp(wl, table_wl, values)))
    return jnp.asarray(w / w.sum(), jnp.result_type(float) if dtype is None else dtype)


def _solar(solar):
    if solar is None:
        table = am15g()
        return np.asarray(table.wavelength, float), np.asarray(table.irradiance, float)
    if isinstance(solar, SpectralTable):
        return solar.wavelength, solar.values
    return tuple(np.asarray(v, float) for v in solar)


def photometric_weights(wavelengths, *, illuminant="D65", efficiency="photopic", band=(380e-9, 780e-9), dtype=None) -> Array:
    """Weights ``(n_wl,)`` with sum 1 for the visible transmittance: light source times eye sensitivity."""
    light = load_illuminant(illuminant) if isinstance(illuminant, str) else illuminant
    eye = load_luminous_efficiency(efficiency) if isinstance(efficiency, str) else efficiency
    product = np.interp(eye.wavelength, light.wavelength, light.values) * eye.values
    return _normalised(wavelengths, eye.wavelength, product, band, dtype)


def solar_weights(wavelengths, *, solar=None, band=(300e-9, 2500e-9), dtype=None) -> Array:
    """Weights for solar averages. ``solar`` is ``None`` (AM1.5G), a ``SpectralTable`` or ``(wavelength_m, irradiance)``."""
    return _normalised(wavelengths, *_solar(solar), band, dtype)


def uv_weights(wavelengths, *, solar=None, band=(300e-9, 380e-9), dtype=None) -> Array:
    """Weights for the ultraviolet part of the sun."""
    return _normalised(wavelengths, *_solar(solar), band, dtype)


def damage_weights(wavelengths, *, solar=None, band=(300e-9, 700e-9), dtype=None) -> Array:
    """Weights for the fading of materials, ``solar * exp(3.6 - 12 wavelength_um)`` (CIE 89/3 relative damage function)."""
    wl, sun = _solar(solar)
    return _normalised(wavelengths, wl, sun * np.exp(3.6 - 12.0 * wl * 1e6), band, dtype)


def weighted_average(values, weights) -> Array:
    """``sum(values * weights)`` over the wavelength axis. Pure."""
    return integrate(values, weights)


luminous_transmittance = luminous_reflectance = uv_transmittance = cie_damage_factor = weighted_average
solar_direct_transmittance = solar_direct_reflectance = weighted_average


def solar_direct_absorptance(T, R, weights) -> Array:
    """``1 - transmittance - reflectance`` of the solar average. Pure."""
    return 1 - weighted_average(T, weights) - weighted_average(R, weights)

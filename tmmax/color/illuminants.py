"""Illuminants from formulas."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import units
from ..io.color_tables import SpectralTable, load_daylight_basis
from ..spectra.planck import planck_radiance_wl

__all__ = [
    "daylight_chromaticity",
    "daylight_illuminant",
    "daylight_spd",
    "illuminant_from_arrays",
    "planck_illuminant",
]


def planck_illuminant(wavelengths, temperature, *, c2=None) -> Array:
    """Black-body spectrum, 100 at 560 nm. Pure. CIE illuminant A uses ``temperature=2848, c2=1.435e-2``."""
    return 100 * planck_radiance_wl(wavelengths, temperature, c2=c2) / planck_radiance_wl(560e-9, temperature, c2=c2)


def daylight_chromaticity(cct) -> Array:
    """``(x, y)`` of CIE daylight between 4000 K and 25000 K. Pure."""
    t = 1e3 / jnp.asarray(cct)
    low = 0.244063 + 0.09911 * t + 2.9678 * t**2 - 4.6070 * t**3
    high = 0.237040 + 0.24748 * t + 1.9018 * t**2 - 2.0064 * t**3
    x = jnp.where(jnp.asarray(cct) <= 7000, low, high)
    return jnp.stack([x, -3.0 * x**2 + 2.870 * x - 0.275], -1)


def daylight_spd(cct, wavelengths, basis) -> Array:
    """CIE daylight spectrum, 100 at 560 nm. Pure; ``basis = (wavelength_m (K,), S0 S1 S2 (K, 3))``."""
    x, y = daylight_chromaticity(cct)
    m = 0.0241 + 0.2562 * x - 0.7341 * y
    m1, m2 = (-1.3515 - 1.7703 * x + 5.9114 * y) / m, (0.0300 - 31.4424 * x + 30.0717 * y) / m
    s = basis[1] @ jnp.stack([jnp.ones_like(m1), m1, m2])
    return jnp.interp(jnp.asarray(wavelengths), jnp.asarray(basis[0]), s)


def daylight_illuminant(cct, wavelengths=None) -> SpectralTable:
    """CIE daylight of a colour temperature as a table (host side).

    The nominal temperatures of D50 and D65 refer to an old value of ``c2``: D65 is 6504 K and D50 is 5003 K.
    """
    if not 4000 <= float(cct) <= 25000:
        raise ValueError(f"CIE daylight is defined from 4000 K to 25000 K, got {cct}")
    b = load_daylight_basis()
    wl = b.wavelength if wavelengths is None else np.asarray(wavelengths, float)
    x, y = (float(v) for v in daylight_chromaticity(float(cct)))
    m = 0.0241 + 0.2562 * x - 0.7341 * y
    m1, m2 = (-1.3515 - 1.7703 * x + 5.9114 * y) / m, (0.0300 - 31.4424 * x + 30.0717 * y) / m
    values = np.interp(wl, b.wavelength, b.values @ np.array([1.0, m1, m2]))
    return SpectralTable(f"daylight {float(cct):g} K", "illuminant", wl, values)


def illuminant_from_arrays(wavelength, spd, *, wavelength_unit="nm", name="user") -> SpectralTable:
    """Your own light source, for example an LED (host side). ``wavelength_unit`` is ``"nm"``, ``"um"`` or ``"m"``."""
    scale = {"nm": units.nm, "um": units.um, "m": 1.0}
    if wavelength_unit not in scale:
        raise ValueError(f"wavelength_unit must be one of {list(scale)}, got {wavelength_unit!r}")
    wl, spd = np.asarray(wavelength, float) * scale[wavelength_unit], np.asarray(spd, float)
    if wl.shape != spd.shape or wl.ndim != 1 or (np.diff(wl) <= 0).any() or (spd < 0).any():
        raise ValueError("give two arrays of one length, with ascending wavelengths and a spectrum that is not negative")
    return SpectralTable(name, "illuminant", wl, spd)

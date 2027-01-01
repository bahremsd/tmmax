"""Black-body radiation (pure)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import units

__all__ = ["SIGMA_SB", "planck_band_fraction", "planck_radiance_freq", "planck_radiance_wl"]

SIGMA_SB = 2 * np.pi**5 * units.K_BOLTZMANN**4 / (15 * units.H_PLANCK**3 * units.C_LIGHT**2)  # W m^-2 K^-4
_C2 = units.H_PLANCK * units.C_LIGHT / units.K_BOLTZMANN  # m K


def _bose(x):
    """``1 / (exp(x) - 1)`` without overflow for large ``x``."""
    return jnp.exp(-x) / -jnp.expm1(-x)


def planck_radiance_wl(wavelength, temperature, *, c2=None) -> Array:
    """Spectral radiance in W m^-2 sr^-1 per metre of wavelength. ``c2`` replaces ``h c / k_B`` (m K) for old standards."""
    um = jnp.asarray(wavelength) * 1e6  # powers of metres underflow in float32
    x = (_C2 if c2 is None else c2) * 1e6 / (um * temperature)
    return (2e30 * units.H_PLANCK * units.C_LIGHT**2) / um**5 * _bose(x)


def planck_radiance_freq(omega, temperature) -> Array:
    """Spectral radiance in W m^-2 sr^-1 per rad/s, for ``omega`` in rad/s."""
    u = jnp.asarray(omega) * 1e-15
    x = units.H_PLANCK / (2 * np.pi * units.K_BOLTZMANN) * 1e15 * u / temperature
    return (units.H_PLANCK * 1e45 / (8 * np.pi**4 * units.C_LIGHT**2)) * u**3 * _bose(x)


def planck_band_fraction(wl_min, wl_max, temperature) -> Array:
    """Part of ``sigma T^4 / pi`` that a black body emits between two wavelengths (series expansion, no grid)."""

    def below(wl):  # fraction emitted at wavelengths shorter than wl
        x = _C2 / (wl * temperature)
        m = jnp.arange(1, 31)
        big = jnp.maximum(x, 1.0)
        series = jnp.sum(jnp.exp(-m * big) * (big**3 / m + 3 * big**2 / m**2 + 6 * big / m**3 + 6 / m**4))
        s = jnp.minimum(x, 1.0)
        small = s**3 * (1 / 3 - s / 8 + s**2 / 60 - s**4 / 5040 + s**6 / 272160 - s**8 / 13305600 + s**10 / 622702080)
        return jnp.where(x >= 1, 15 / np.pi**4 * series, 1 - 15 / np.pi**4 * small)

    f = jnp.vectorize(below)
    return f(jnp.asarray(wl_max, float)) - f(jnp.asarray(wl_min, float))

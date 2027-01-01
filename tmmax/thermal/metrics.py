"""Figures of merit of solar absorbers, thermophotovoltaic emitters and low-emissivity coatings.

Absorptance equals emissivity at every wavelength and angle (Kirchhoff), so all functions take spectra of :mod:`tmmax.thermal.emissivity`.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..spectra.weights import integrate
from .emissivity import band_emissivity, emitted_power

__all__ = [
    "TPVMetrics",
    "lowe_normal_emissivity",
    "photothermal_efficiency",
    "solar_absorptance",
    "thermal_emittance",
    "tpv_metrics",
    "tpv_spectral_efficiency",
]

STEFAN_BOLTZMANN = 5.670374419e-8  # W m^-2 K^-4


def solar_absorptance(A, weights) -> Array:
    """Absorbed fraction of the sunlight; ``weights = tmmax.spectra.make_spectral_weights(wavelengths, tmmax.spectra.am15g())``."""
    return integrate(A, weights) / jnp.sum(weights)


def thermal_emittance(eps, wavelengths, T, *, band=None) -> Array:
    """Emissivity averaged over the black-body spectrum at the temperature ``T`` in kelvin."""
    return band_emissivity(eps, wavelengths, T, band=band)


def photothermal_efficiency(alpha_s, eps_th, T, *, concentration=1.0, irradiance=1000.0) -> Array:
    """Useful heat over incident sunlight: ``alpha_s - eps_th sigma T^4 / (C I)``. Negative means that the absorber cools."""
    return alpha_s - eps_th * STEFAN_BOLTZMANN * jnp.asarray(T) ** 4 / (concentration * irradiance)


class TPVMetrics(NamedTuple):
    """How well an emitter matches a cell with the band edge ``bandgap_wavelength``."""

    spectral_efficiency: Array  # emitted energy that the ideal cell can use
    in_band_power: Array  # W / m^2 below the band-edge wavelength
    in_band_fraction: Array
    out_of_band_ratio: Array  # out-of-band over in-band power


def tpv_metrics(eps_h, wavelengths, T, bandgap_wavelength, *, edge_width=0.0) -> TPVMetrics:
    """Metrics from the hemispherical emissivity. ``edge_width > 0`` (metres) smooths the band edge so that it can be optimized."""
    wl, edge = jnp.asarray(wavelengths), jnp.asarray(bandgap_wavelength)
    if isinstance(edge_width, (int, float)) and edge_width == 0:
        inside = (wl <= edge).astype(jnp.result_type(float))
    else:
        inside = jax.nn.sigmoid((edge - wl) / edge_width)
    total = emitted_power(eps_h, wl, T)
    band = emitted_power(eps_h * inside, wl, T)
    useful = emitted_power(eps_h * inside * wl / edge, wl, T)
    return TPVMetrics(useful / total, band, band / total, (total - band) / band)


def tpv_spectral_efficiency(eps_h, wavelengths, T, bandgap_wavelength, *, edge_width=0.0) -> Array:
    """``spectral_efficiency`` of :func:`tpv_metrics`: photons above the gap count with the energy of the gap."""
    return tpv_metrics(eps_h, wavelengths, T, bandgap_wavelength, edge_width=edge_width).spectral_efficiency


def lowe_normal_emissivity(R_normal, wavelengths, *, T_normal=None, temperature=283.0, band=(5e-6, 50e-6)) -> Array:
    """Normal emissivity of coated glass, ``1 - R`` averaged over the black body at ``temperature``.

    EN 12898 uses 30 tabulated wavelengths with this weighting. This is the integral over your grid, so expect small differences to a certificate.
    """
    eps = 1 - jnp.asarray(R_normal) - (0 if T_normal is None else jnp.asarray(T_normal))
    return band_emissivity(eps, wavelengths, temperature, band=band)

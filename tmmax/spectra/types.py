"""Data type of a light source."""

from __future__ import annotations

from typing import NamedTuple

from jax import Array

__all__ = ["SourceSpectrum"]


class SourceSpectrum(NamedTuple):
    """Spectral irradiance on strictly increasing wavelengths (not ``tmmax.Spectrum``, the optical result)."""

    wavelength: Array  # (n,) metres
    irradiance: Array  # (n,) W m^-2 m^-1

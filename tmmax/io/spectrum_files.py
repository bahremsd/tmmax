"""Read light-source files of the user."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..spectra.atmosphere import AtmosphereTable
from ..spectra.solar import spectrum_from_arrays
from ..spectra.types import SourceSpectrum

__all__ = ["load_atmosphere", "load_spectrum"]


def _rows(path):
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        parts = line.replace(",", " ").replace(";", " ").split()
        try:
            yield [float(x) for x in parts[:2]]
        except ValueError:
            continue  # header or comment


def load_spectrum(path, *, wavelength_unit="nm", irradiance_unit="W/m2/nm") -> SourceSpectrum:
    """Read a two-column text file (wavelength, spectral irradiance); header lines are skipped."""
    rows = [r for r in _rows(path) if len(r) == 2]
    if len(rows) < 2:
        raise ValueError(f"{path} has no two-column numeric table")
    table = np.array(rows)
    return spectrum_from_arrays(table[:, 0], table[:, 1], wavelength_unit=wavelength_unit, irradiance_unit=irradiance_unit)


def load_atmosphere(path, *, wavelength_unit="um") -> AtmosphereTable:
    """Read a zenith transmittance (two columns: wavelength, transmittance 0 to 1), for example an ATRAN or MODTRAN export."""
    scale = {"nm": 1e-9, "um": 1e-6, "m": 1.0}
    if wavelength_unit not in scale:
        raise ValueError(f"wavelength_unit must be one of {list(scale)}, got {wavelength_unit!r}")
    rows = [r for r in _rows(path) if len(r) == 2]
    if len(rows) < 2:
        raise ValueError(f"{path} has no two-column numeric table")
    wl, t = np.array(sorted(rows)).T
    if (t < 0).any() or (t > 1).any():
        raise ValueError(f"{path}: transmittance must lie between 0 and 1 (not percent)")
    return AtmosphereTable(wl * scale[wavelength_unit], t)

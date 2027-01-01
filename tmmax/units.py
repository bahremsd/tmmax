"""Unit constants and converters. The new API uses metres, seconds and radians everywhere.

The constants are plain Python floats: ``550 * nm`` keeps the dtype of the array it multiplies.
"""

import math

__all__ = [
    "C_LIGHT",
    "HC_EV_M",
    "H_PLANCK",
    "K_BOLTZMANN",
    "Q_ELECTRON",
    "cm",
    "deg",
    "eV_to_m",
    "fs",
    "fs2",
    "fs3",
    "m_to_eV",
    "m_to_wavenumber_cm1",
    "mm",
    "nm",
    "um",
    "wavenumber_cm1_to_m",
]

nm = 1e-9
um = 1e-6
mm = 1e-3
cm = 1e-2
fs = 1e-15
fs2 = 1e-30
fs3 = 1e-45
deg = math.pi / 180

#: Exact SI 2019 constants.
H_PLANCK = 6.62607015e-34  # J s
C_LIGHT = 299792458.0  # m/s
Q_ELECTRON = 1.602176634e-19  # C
K_BOLTZMANN = 1.380649e-23  # J/K

#: Planck constant times the speed of light in eV m.
HC_EV_M = H_PLANCK * C_LIGHT / Q_ELECTRON


def eV_to_m(energy_eV):
    """Photon energy in eV to vacuum wavelength in metres."""
    return HC_EV_M / energy_eV


def m_to_eV(wavelength_m):
    """Vacuum wavelength in metres to photon energy in eV."""
    return HC_EV_M / wavelength_m


def wavenumber_cm1_to_m(wavenumber_cm1):
    """Wavenumber ``1/lambda`` in 1/cm to vacuum wavelength in metres."""
    return 1e-2 / wavenumber_cm1


def m_to_wavenumber_cm1(wavelength_m):
    """Vacuum wavelength in metres to wavenumber ``1/lambda`` in 1/cm."""
    return 1e-2 / wavelength_m

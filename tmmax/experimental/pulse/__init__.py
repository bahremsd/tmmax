"""Pulses that go through dispersive optics, and prism and grating pairs. Experimental."""

from .elements import grating_pair, prism_pair
from .pulse import (
    Pulse,
    apply_amplitude,
    apply_dispersion,
    check_window,
    fourier_limit,
    fwhm,
    gaussian_pulse,
    omega_grid,
    peak_ratio,
    pulse_from_spectrum,
    rms_width,
    satellite_fraction,
    sech2_pulse,
    time_domain,
)

__all__ = [
    "Pulse",
    "apply_amplitude",
    "apply_dispersion",
    "check_window",
    "fourier_limit",
    "fwhm",
    "gaussian_pulse",
    "grating_pair",
    "omega_grid",
    "peak_ratio",
    "prism_pair",
    "pulse_from_spectrum",
    "rms_width",
    "satellite_fraction",
    "sech2_pulse",
    "time_domain",
]

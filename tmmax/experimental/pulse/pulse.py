"""A pulse as its spectrum on a uniform frequency grid (rad/fs).

``E(t) = integral E(w) exp(-i w t) dw / (2 pi)``, so a positive group delay moves the pulse to later times. ``|E|^2`` is a power: a mirror multiplies the
field with ``sqrt(R) exp(i phase)``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from ...ultrafast import omega_to_wavelength, wavelength_to_omega

__all__ = [
    "Pulse",
    "apply_amplitude",
    "apply_dispersion",
    "check_window",
    "fourier_limit",
    "fwhm",
    "gaussian_pulse",
    "omega_grid",
    "peak_ratio",
    "pulse_from_spectrum",
    "rms_width",
    "satellite_fraction",
    "sech2_pulse",
    "time_domain",
]


class Pulse(NamedTuple):
    """Complex spectral field ``E(omega)`` on a uniform grid in rad/fs."""

    omega: Array  # (n,) rad/fs, uniform and rising
    field: Array  # (n,) complex spectrum
    omega0: Array  # carrier


def omega_grid(center_wavelength, *, n_points: int = 4096, time_window: float = 2000.0) -> Array:
    """Frequencies around the carrier for a time window in fs. The time step is ``time_window / n_points``."""
    step = 2 * np.pi / time_window
    return wavelength_to_omega(jnp.asarray(center_wavelength, jnp.result_type(float))) + step * (jnp.arange(n_points) - n_points // 2)


def _make(omega, center, amplitude):
    w0 = wavelength_to_omega(jnp.asarray(center, omega.dtype))
    return Pulse(omega, amplitude(omega - w0) + 0j, w0)


def gaussian_pulse(omega, *, center_wavelength, fwhm_fs) -> Pulse:
    """Fourier-limited Gaussian; ``fwhm_fs`` is the width of the intensity."""
    return _make(jnp.asarray(omega), center_wavelength, lambda x: jnp.exp(-((x * fwhm_fs) ** 2) / (8 * np.log(2))))


def sech2_pulse(omega, *, center_wavelength, fwhm_fs) -> Pulse:
    """Fourier-limited sech^2 pulse."""
    T = fwhm_fs / (2 * np.log(1 + np.sqrt(2)))
    return _make(jnp.asarray(omega), center_wavelength, lambda x: 1 / jnp.cosh(jnp.pi * T * x / 2))


def pulse_from_spectrum(wavelengths, intensity, omega, *, center_wavelength=None) -> Pulse:
    """Pulse with a flat phase from a measured spectrum per wavelength; the density per frequency is ``S wl^2 / (2 pi c)``."""
    wl, s = np.asarray(wavelengths, float), np.asarray(intensity, float)
    order = np.argsort(wl)
    wl, s = wl[order], np.maximum(s[order], 0) * wl[order] ** 2
    at = omega_to_wavelength(jnp.asarray(omega))
    density = jnp.interp(at, jnp.asarray(wl), jnp.asarray(s / s.max()), left=0.0, right=0.0)
    center = np.trapezoid(wl * s, wl) / np.trapezoid(s, wl) if center_wavelength is None else center_wavelength
    return Pulse(jnp.asarray(omega), jnp.sqrt(density) + 0j, wavelength_to_omega(jnp.asarray(center, density.dtype)))


def apply_amplitude(pulse: Pulse, amplitude) -> Pulse:
    """Multiply with a complex transfer function on the same grid."""
    return pulse._replace(field=pulse.field * amplitude)


def apply_dispersion(pulse: Pulse, disp, *, angle_index: int = 0) -> Pulse:
    """Send the pulse through an element: a ``Dispersion`` or ``PhaseDerivatives`` of ``tmmax.ultrafast`` on the grid ``pulse.omega``."""
    phase, power = (x[angle_index] if jnp.ndim(x) == 2 else x for x in (disp.phase, disp.power))
    return apply_amplitude(pulse, jnp.sqrt(jnp.maximum(power, 0)) * jnp.exp(1j * phase))


def _mean_delay(field, step):
    turn = field[1:] * jnp.conj(field[:-1])
    return jnp.angle(jnp.sum(turn)) / step  # intensity-weighted slope of the phase, without unwrapping


def time_domain(pulse: Pulse, *, centre: bool = True) -> tuple[Array, Array]:
    """``(t, E(t))`` with ``t`` in fs and the carrier removed; ``centre`` takes out the mean group delay."""
    n = pulse.omega.shape[0]
    step = pulse.omega[1] - pulse.omega[0]
    field = pulse.field
    x = pulse.omega - pulse.omega0
    if centre:
        field = field * jnp.exp(-1j * _mean_delay(field, step) * x)
    dt = 2 * jnp.pi / (n * step)
    t = dt * (jnp.arange(n) - n // 2)
    # sum over w of E(w) exp(-i w t): a forward transform; the shifts put w = 0 and t = 0 in the middle
    out = jnp.fft.fftshift(jnp.fft.fft(jnp.fft.ifftshift(field))) * step / (2 * jnp.pi)
    offset = x[n // 2]  # the carrier need not lie on the grid
    return t, out * jnp.exp(-1j * offset * t)


def fourier_limit(pulse: Pulse) -> tuple[Array, Array]:
    """The shortest pulse with the same power spectrum."""
    return time_domain(pulse._replace(field=jnp.abs(pulse.field) + 0j))


def fwhm(t, intensity) -> Array:
    """Full width at half maximum, between the outermost crossings (for reports, not for gradients)."""
    y = intensity - jnp.max(intensity) / 2
    above = y >= 0
    n = y.shape[0]
    i, j = jnp.argmax(above), n - 1 - jnp.argmax(above[::-1])
    left = t[i - 1] + y[i - 1] / (y[i - 1] - y[i]) * (t[i] - t[i - 1])
    right = t[j] + y[j] / (y[j] - y[(j + 1) % n]) * (t[(j + 1) % n] - t[j])
    return right - left


def rms_width(t, intensity) -> Array:
    """Standard deviation of the intensity in time: smooth, so use it as a merit."""
    total = jnp.sum(intensity)
    mean = jnp.sum(t * intensity) / total
    return jnp.sqrt(jnp.sum((t - mean) ** 2 * intensity) / total)


def peak_ratio(pulse: Pulse) -> Array:
    """Peak power over that of the Fourier-limited pulse with the same spectrum."""
    power = lambda out: jnp.max(jnp.abs(out[1]) ** 2)
    return power(time_domain(pulse)) / power(fourier_limit(pulse))


def satellite_fraction(pulse: Pulse, *, window_fwhm=2.0) -> Array:
    """Share of the energy further than ``window_fwhm`` Fourier-limited widths from the peak."""
    t, field = time_domain(pulse)
    y = jnp.abs(field) ** 2
    t0, limit = fourier_limit(pulse)
    width = fwhm(t0, jnp.abs(limit) ** 2)
    return jnp.sum(jnp.where(jnp.abs(t - t[jnp.argmax(y)]) > window_fwhm * width, y, 0)) / jnp.sum(y)


def check_window(pulse: Pulse, disp) -> list[str]:
    """Say when the group delays of an element do not fit into the time window, so that the pulse wraps around (host side)."""
    window = float(2 * np.pi / (pulse.omega[1] - pulse.omega[0]))
    weight = np.abs(np.asarray(pulse.field)) ** 2
    gd = np.ravel(np.asarray(disp.gd))[: weight.size]
    spread = np.ptp(gd[weight > 1e-4 * weight.max()])
    return (
        [f"the group delay spreads over {spread:.0f} fs but the window is only {window:.0f} fs; use a finer frequency grid"]
        if spread > window / 2
        else []
    )

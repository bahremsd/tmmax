"""Film thickness from the fringes of a reflectance spectrum."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..materials import is_material, nk
from .least_squares import least_squares

__all__ = ["FFTThickness", "calibrated_reflectance", "fft_thickness", "fringe_thickness", "refine_thickness"]


class FFTThickness(NamedTuple):
    """Thickness from the strongest fringe frequency."""

    d: Array  # () or (n_spectra,) metres; NaN when no peak lies above d_min
    spectrum: Array  # amplitude on d_axis
    d_axis: Array  # metres


def _phase_axis(wavelength, n_film, aoi, n_incidence):
    """``x = n cos(theta_film) / wavelength``: fringes are periodic in x with period ``1 / (2 d)``."""
    n = jnp.real(nk(n_film, wavelength)) if is_material(n_film) else jnp.asarray(n_film)
    return jnp.sqrt(n**2 - (n_incidence * jnp.sin(aoi)) ** 2) / wavelength


def fft_thickness(wavelength, R, *, n_film, aoi=0.0, n_incidence=1.0, window: str = "hann", zero_pad: int = 8, d_min=None) -> FFTThickness:
    """Thickness of a transparent film from the Fourier transform of its fringes. Pure.

    ``R`` is ``(..., n_wl)``, wavelengths in metres and ascending, ``n_film`` a number, ``(n_wl,)`` values or a material. The answer is a
    start value: its resolution is about ``1 / (2 span of n/wavelength)`` and a finite window shifts the peak. Refine it with
    :func:`refine_thickness`.
    """
    wavelength, R = jnp.asarray(wavelength), jnp.asarray(R)
    n = wavelength.shape[0]
    x = _phase_axis(wavelength, n_film, aoi, n_incidence)[::-1] * jnp.ones(n)
    R = jnp.broadcast_to(R[..., ::-1], (*R.shape[:-1], n))
    even = jnp.linspace(x[0], x[-1], n)
    span = x[-1] - x[0]
    y = jnp.interp(even, x, R) if R.ndim == 1 else jnp.stack([jnp.interp(even, x, r) for r in R.reshape(-1, n)]).reshape(R.shape)
    t = np.linspace(-1, 1, n)
    trend = np.stack([np.ones(n), t, t * t])
    q = np.linalg.qr(trend.T)[0]
    y = y - (y @ q) @ q.T  # constant and slow drift
    if window == "hann":
        y = y * np.hanning(n)
    elif window != "none":
        raise ValueError(f"window must be 'hann' or 'none', got {window!r}")
    length = int(2 ** np.ceil(np.log2(n * zero_pad)))
    spec = jnp.abs(jnp.fft.rfft(y, length))
    d_axis = jnp.arange(spec.shape[-1]) * (n - 1) / (length * span * 2)
    low = 1 / span if d_min is None else d_min  # two fringes in the window
    inside = jnp.where(d_axis >= low, spec, 0)
    i = jnp.clip(jnp.argmax(inside, axis=-1), 1, spec.shape[-1] - 2)
    a, b, c = (jnp.take_along_axis(spec, i[..., None] + k, axis=-1)[..., 0] for k in (-1, 0, 1))
    shift = 0.5 * (a - c) / (a - 2 * b + c)
    is_peak = (b >= a) & (b >= c) & (b > 0)
    d = jnp.where(is_peak, (i + shift) * d_axis[1], jnp.nan)
    return FFTThickness(d, spec, d_axis)


def fringe_thickness(wavelength, R, *, n_film, aoi=0.0, n_incidence=1.0) -> float:
    """Thickness from the distance between neighbouring extrema (host side); for films with two or three fringes."""
    from scipy.signal import find_peaks

    x = np.asarray(_phase_axis(jnp.asarray(wavelength), n_film, aoi, n_incidence), float) * np.ones(np.size(wavelength))
    R = np.asarray(R, float)
    level = 0.05 * np.ptp(R)
    peaks = np.sort(np.concatenate([find_peaks(v, prominence=level)[0] for v in (R, -R)]))
    if peaks.size < 2:
        raise ValueError(f"found {peaks.size} fringe extrema; at least 2 are needed")
    steps = np.abs(np.diff(x[peaks]))
    return float(1 / (4 * np.median(steps)))


def calibrated_reflectance(I_sample, I_reference, R_reference_model, *, I_dark=0.0) -> Array:
    """Absolute reflectance from raw counts and the calculated reflectance of the reference (often bare silicon). Pure."""
    dark = jnp.asarray(I_dark)
    return (I_sample - dark) / (I_reference - dark) * R_reference_model


def refine_thickness(model, data, d0, *, name: str = "thickness[0]", halfwidth=None, n_start: int = 41, **kw):
    """Fit ``model`` with a thickness scan around ``d0`` (for example from :func:`fft_thickness`).

    ``halfwidth`` in metres defaults to one fringe order, ``wavelength / 2`` at the longest wavelength.
    """
    d0 = float(d0)
    if not np.isfinite(d0):
        raise ValueError("d0 is not finite: the Fourier spectrum had no clear peak")
    width = float(np.max(np.asarray(data.wavelength))) / 2 if halfwidth is None else halfwidth
    low = max(d0 - width, d0 * 1e-3)
    spec = model.specs[name]
    low, high = max(low, spec.lower or 0.0), min(d0 + width, spec.upper or np.inf)
    return least_squares(model, data, scan={name: np.linspace(low, high, n_start)}, **kw)

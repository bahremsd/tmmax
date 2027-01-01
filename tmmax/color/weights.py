"""From a spectrum to XYZ with one matrix product."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..io.color_tables import SpectralTable, load_illuminant, load_observer
from ..spectra import spectral_weights

__all__ = ["ColorimetricWeights", "emission_to_XYZ", "extended_weights", "make_colorimetric_weights", "spectrum_to_XYZ"]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["wavelengths", "W", "white_XYZ"],
    meta_fields=["observer", "illuminant", "extrapolation"],
)
@dataclass(frozen=True, eq=False)
class ColorimetricWeights:
    """``XYZ = spectrum @ W`` for spectra on ``wavelengths``; ``white_XYZ`` is the perfect white with ``Y = 100``."""

    wavelengths: Array  # (n_wl,) metres
    W: Array  # (n_wl, 3)
    white_XYZ: Array  # (3,)
    observer: str
    illuminant: str
    extrapolation: str


def extended_weights(wavelengths, table_wl, table, extrapolation: str) -> np.ndarray:
    """Weights ``(n_wl, C)`` for a spectrum that is continued beyond its grid: ``"hold"``, ``"linear"`` or ``"zero"``."""
    x = np.asarray(wavelengths, float)
    if x.ndim != 1 or x.size < 2 or (np.diff(x) <= 0).any():
        raise ValueError("wavelengths must be ascending and have at least two values")
    if extrapolation == "zero":
        return spectral_weights(x, (table_wl, table))
    if extrapolation not in ("hold", "linear"):
        raise ValueError(f"extrapolation must be 'hold', 'linear' or 'zero', got {extrapolation!r}")
    low, high = table_wl[0] < x[0], table_wl[-1] > x[-1]
    grid = np.concatenate([table_wl[:1] if low else [], x, table_wl[-1:] if high else []])
    w = spectral_weights(grid, (table_wl, table))
    core = w[int(low) : w.shape[0] - int(high)].copy()
    for ghost, end, inner, present in ((0, 0, 1, low), (-1, -1, -2, high)):
        if present:
            slope = 0.0 if extrapolation == "hold" else (grid[ghost] - x[end]) / (x[end] - x[inner])
            core[end] += (1 + slope) * w[ghost]
            core[inner] -= slope * w[ghost]
    return core


def _product(observer: SpectralTable, light: SpectralTable):
    """Light times colour-matching functions on the 1 nm grid of the observer."""
    wl = observer.wavelength
    return wl, np.interp(wl, light.wavelength, light.values)[:, None] * observer.values


def make_colorimetric_weights(wavelengths, *, extrapolation: str, observer="CIE1931_2", illuminant="D65", dtype=None) -> ColorimetricWeights:
    """Build the weights for a wavelength grid in metres (host side, once per grid).

    ``extrapolation`` says what the spectrum does outside the grid but inside the visible range: ``"hold"`` keeps the end values (usual
    choice), ``"linear"`` continues the slope, ``"zero"`` loses the light. ``illuminant`` is a name or a ``SpectralTable``. The spectrum is taken as
    straight lines between its points; the integral is exact for that.
    """
    obs = load_observer(observer) if isinstance(observer, str) else observer
    light = load_illuminant(illuminant) if isinstance(illuminant, str) else illuminant
    table_wl, table = _product(obs, light)
    white = np.trapezoid(table, table_wl, axis=0)
    scale = 100 / white[1]
    dtype = jnp.result_type(float) if dtype is None else dtype
    W = extended_weights(wavelengths, table_wl, table, extrapolation) * scale
    return ColorimetricWeights(
        jnp.asarray(wavelengths, dtype),
        jnp.asarray(W, dtype),
        jnp.asarray(white * scale, dtype),
        obs.name,
        light.name,
        extrapolation,
    )


def spectrum_to_XYZ(spectrum, weights: ColorimetricWeights) -> Array:
    """Reflectance or transmittance ``(..., n_wl)`` to XYZ ``(..., 3)``. Pure."""
    return jnp.asarray(spectrum) @ weights.W


def emission_to_XYZ(spd, wavelengths, *, extrapolation: str = "zero", observer="CIE1931_2", absolute: bool = False) -> Array:
    """XYZ of a light source ``spd (..., n_wl)`` (host side). ``absolute=True`` multiplies with 683 lm/W; otherwise ``Y = 100``."""
    obs = load_observer(observer) if isinstance(observer, str) else observer
    W = extended_weights(wavelengths, obs.wavelength, obs.values, extrapolation)
    XYZ = jnp.asarray(spd) @ jnp.asarray(W, jnp.result_type(float))
    return 683.0 * XYZ if absolute else 100 * XYZ / XYZ[..., 1:2]

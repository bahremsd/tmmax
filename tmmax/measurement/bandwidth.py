"""Finite spectral bandwidth: a spectrum seen through a slit function."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .quadrature import FWHM_PER_SIGMA, gauss_hermite, gauss_legendre

__all__ = ["SpectralQuadrature", "bandwidth_average", "expand_wavelengths", "reduce_bandwidth", "slit_quadrature"]


@partial(jax.tree_util.register_dataclass, data_fields=["offsets", "weights"], meta_fields=["space"])
@dataclass(frozen=True, eq=False)
class SpectralQuadrature:
    """Offsets around every nominal wavelength: metres for ``"wavelength"``, 1/m for ``"wavenumber"``."""

    offsets: Array  # (n_k,)
    weights: Array  # (n_k,), sum 1
    space: str = "wavelength"


def slit_quadrature(fwhm: float, *, shape: str = "triangle", n: int = 9, space: str = "wavelength") -> SpectralQuadrature:
    """Nodes of a slit function with full width at half maximum ``fwhm`` (metres, or 1/m in wavenumber space).

    ``"triangle"`` is a monochromator with equal slits (``2n`` nodes), ``"rectangle"`` and ``"gaussian"`` have ``n`` nodes. Take
    enough nodes to resolve the fringes inside the slit.
    """
    if space not in ("wavelength", "wavenumber"):
        raise ValueError(f"space must be 'wavelength' or 'wavenumber', got {space!r}")
    if shape == "triangle":
        x, w = gauss_legendre(n, 0, fwhm)
        w = w * (1 - x / fwhm) / fwhm
        x, w = np.concatenate([-x[::-1], x]), np.concatenate([w[::-1], w])
    elif shape == "rectangle":
        x, w = gauss_legendre(n, -fwhm / 2, fwhm / 2)
        w = w / fwhm
    elif shape == "gaussian":
        x, w = gauss_hermite(n)
        x = x * fwhm / FWHM_PER_SIGMA
    else:
        raise ValueError(f"shape must be 'triangle', 'rectangle' or 'gaussian', got {shape!r}")
    dtype = jnp.result_type(float)
    return SpectralQuadrature(jnp.asarray(x, dtype), jnp.asarray(w / w.sum(), dtype), space)


def expand_wavelengths(wavelengths, quad: SpectralQuadrature) -> Array:
    """All sampled wavelengths ``(n_wl * n_k,)``, the nominal wavelength being the slow axis."""
    wl = jnp.asarray(wavelengths)[:, None]
    if quad.space == "wavelength":
        return (wl + quad.offsets).reshape(-1)
    return (wl / (1 + quad.offsets * wl)).reshape(-1)


def reduce_bandwidth(expanded, quad: SpectralQuadrature, n_wl: int):
    """Contract ``(..., n_wl * n_k)`` to ``(..., n_wl)`` for every leaf."""
    w = quad.weights
    return jax.tree_util.tree_map(lambda x: x.reshape(x.shape[:-1] + (n_wl, w.shape[0])) @ w.astype(jnp.real(x).dtype), expanded)


def bandwidth_average(spectrum_fn: Callable[[Array], Array], wavelengths, quad: SpectralQuadrature):
    """Average ``spectrum_fn(wavelengths) -> (..., n_wl)`` over the slit with one call on the expanded grid.

    ``spectrum_fn`` returns powers (R, T, A), never complex amplitudes.
    """
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    return reduce_bandwidth(spectrum_fn(expand_wavelengths(wl, quad)), quad, wl.shape[0])

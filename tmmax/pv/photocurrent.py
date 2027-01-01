"""Short-circuit current from layer absorption."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import units
from ..core import PolPair
from ..fields import LayerAbsorption
from ..spectra import SourceSpectrum, am15g, make_spectral_weights, photon_flux_table

__all__ = [
    "Q",
    "active_mask",
    "band_currents",
    "jsc",
    "photon_weights",
    "resolve_spectrum",
    "short_circuit_current",
    "to_mA_per_cm2",
]

Q = units.Q_ELECTRON


def resolve_spectrum(spectrum: SourceSpectrum | None = None) -> SourceSpectrum:
    """``None`` means AM1.5G (ASTM G173-03). Edge: reads the packaged table on first use."""
    if spectrum is None:
        return am15g()
    if not (hasattr(spectrum, "wavelength") and hasattr(spectrum, "irradiance")):
        raise TypeError(f"spectrum must be a SourceSpectrum, got {type(spectrum).__name__}")
    return spectrum


def photon_weights(wavelengths, spectrum: SourceSpectrum | None = None, *, dtype=None) -> Array:
    """Weights ``w (n_wl,)`` in photons m^-2 s^-1 with ``sum(w * f) = int photon_flux(wl) f(wl) dwl``.

    Exact for ``f`` linear between grid points. Host side: build them once per wavelength grid and pass them as data.
    """
    return make_spectral_weights(wavelengths, photon_flux_table(resolve_spectrum(spectrum)), dtype=dtype)


def band_currents(x, w) -> Array:
    """Current density of every channel: ``x (..., n_wl, K)`` and ``w (n_wl,)`` give ``(..., K)`` in A/m^2."""
    return Q * jnp.einsum("...wk,w->...k", jnp.asarray(x), jnp.asarray(w))


def jsc(A, w, active) -> Array:
    """Pure kernel: ``A (n_angles, n_wl, N)``, photon weights ``(n_wl,)`` and a 0/1 mask ``(N,)`` give ``(n_angles,)`` A/m^2."""
    return Q * jnp.einsum("...wk,w,k->...", jnp.asarray(A), jnp.asarray(w), jnp.asarray(active))


def active_mask(active_layers, n_layers: int) -> Array:
    """0/1 mask of the active layers; layers are counted from 0 without the incidence medium."""
    layers = (active_layers,) if isinstance(active_layers, int) else tuple(active_layers)
    if not layers or not all(isinstance(j, (int, np.integer)) and 0 <= j < n_layers for j in layers):
        raise ValueError(f"active_layers must be indices 0..{n_layers - 1} of the inner layers, got {active_layers!r}")
    mask = np.zeros(n_layers)
    mask[list(layers)] = 1
    return jnp.asarray(mask, jnp.result_type(float))


def check_absorption(absorption) -> LayerAbsorption:
    if isinstance(absorption, PolPair):
        raise TypeError("sunlight is unpolarized: compute layer_absorption(..., polarization='u') instead of 'both'")
    return absorption


def iqe_weights(w, iqe, n_wl):
    """Multiply the weights by ``iqe`` (``None``, scalar or ``(n_wl,)``)."""
    if iqe is None:
        return w
    if jnp.shape(iqe) not in ((), (n_wl,)):
        raise ValueError(f"iqe must be a number or have shape ({n_wl},), got {jnp.shape(iqe)}")
    return w * jnp.asarray(iqe, w.dtype)


def short_circuit_current(absorption: LayerAbsorption, wavelengths, *, active_layers, spectrum=None, iqe=None) -> Array:
    """Jsc in A/m^2 per angle: every photon absorbed in the active layers gives ``iqe`` (default 1) electrons.

    ``absorption`` comes from ``tmmax.fields.layer_absorption(stack, wavelengths, polarization="u")``.
    """
    A = check_absorption(absorption).A
    source = resolve_spectrum(spectrum)
    grid, table = np.asarray(wavelengths), np.asarray(source.wavelength)
    if grid[0] >= table[-1] or grid[-1] <= table[0]:
        raise ValueError("the wavelength grid does not overlap the spectrum")
    w = photon_weights(grid, source)
    return jsc(A, iqe_weights(w, iqe, A.shape[-2]), active_mask(active_layers, A.shape[-1]))


def to_mA_per_cm2(j) -> Array:
    """A/m^2 to mA/cm^2."""
    return jnp.asarray(j) * 0.1

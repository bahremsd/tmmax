"""Reference limits and photodetector figures of merit (pure array functions)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import units
from ..spectra import make_spectral_weights, photon_flux_table
from .photocurrent import Q, resolve_spectrum

__all__ = ["lambertian_absorptance", "max_photocurrent", "responsivity", "selectivity", "spectral_peak"]


def max_photocurrent(*, bandgap_ev=None, cutoff_wavelength=None, spectrum=None) -> Array:
    """``q int_0^wl_gap photon_flux dwl`` in A/m^2: every photon above the gap gives one electron. Host side."""
    if (bandgap_ev is None) == (cutoff_wavelength is None):
        raise ValueError("give bandgap_ev or cutoff_wavelength, not both and not neither")
    cut = units.eV_to_m(bandgap_ev) if cutoff_wavelength is None else cutoff_wavelength
    wl, flux = photon_flux_table(resolve_spectrum(spectrum))
    if not wl[0] < cut:
        return jnp.asarray(0.0)
    grid = np.array([wl[0], min(float(cut), float(wl[-1]))])
    return Q * jnp.sum(make_spectral_weights(grid, (wl, flux)))


def lambertian_absorptance(alpha, thickness, n, *, model: str = "yablonovitch") -> Array:
    """Ray-optics light-trapping limit of a slab with a perfect back mirror.

    ``"yablonovitch"``: ``x / (x + 1)`` with ``x = 4 n^2 alpha W`` (J. Opt. Soc. Am. 72, 899, 1982).
    ``"single_pass"``: ``1 - exp(-alpha W)``. A guide for thick, weakly absorbing layers, not a bound for thin films.
    """
    path = jnp.asarray(alpha) * thickness
    if model == "yablonovitch":
        x = 4 * jnp.asarray(n) ** 2 * path
        return x / (x + 1)
    if model == "single_pass":
        return -jnp.expm1(-path)
    raise ValueError(f"model must be 'yablonovitch' or 'single_pass', got {model!r}")


def responsivity(eqe, wavelength) -> Array:
    """``q wl EQE / (h c)`` in A/W for ``eqe (..., n_wl)``."""
    return jnp.asarray(eqe) * jnp.asarray(wavelength) / units.HC_EV_M


def spectral_peak(eqe, wavelength) -> tuple[Array, Array, Array]:
    """``(peak wavelength, peak value, full width at half maximum)`` of ``eqe (..., n_wl)``.

    The half-maximum points are interpolated linearly next to the peak; a side that never falls to one half counts to the
    end of the grid.
    """
    y, x = jnp.asarray(eqe), jnp.asarray(wavelength)
    i = jnp.argmax(y, axis=-1)
    peak = jnp.max(y, axis=-1)
    index = jnp.arange(x.size)
    below = y <= peak[..., None] / 2

    def crossing(side):
        hit = below & ((index > i[..., None]) if side > 0 else (index < i[..., None]))
        rank = jnp.where(hit, index * side, 2 * x.size)
        j = jnp.argmin(rank, axis=-1)
        found = jnp.any(hit, axis=-1)
        near = jnp.clip(j - side, 0, x.size - 1)
        at = lambda k: jnp.take_along_axis(y, k[..., None], -1)[..., 0]  # noqa: E731
        a, b = at(j), at(near)
        t = (peak / 2 - a) / jnp.where(b != a, b - a, 1)
        return jnp.where(found, x[j] + t * (x[near] - x[j]), x[-1] if side > 0 else x[0])

    return x[i], peak, crossing(1) - crossing(-1)


def selectivity(eqe, wavelength, *, band, reject_band) -> Array:
    """Mean of ``eqe`` in ``band = (lo, hi)`` divided by its mean in ``reject_band`` (host-built weights)."""

    def mean(limits):
        lo, hi = limits
        w = make_spectral_weights(wavelength, (np.array([lo, hi]), np.ones(2)))
        return jnp.asarray(eqe) @ w / jnp.sum(w)

    return mean(band) / mean(reject_band)

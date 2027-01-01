"""Thermal emission of coatings. Kirchhoff: a surface emits in every direction and polarization as well as it absorbs."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import spectrum
from ..measurement.cone import diffuse_quadrature
from ..spectra.planck import planck_band_fraction, planck_radiance_wl
from ..stack import Stack

__all__ = [
    "band_emissivity",
    "check_planck_coverage",
    "directional_emissivity",
    "emitted_power",
    "hemispherical_emissivity",
]


def directional_emissivity(stack: Stack, wavelengths, angles=None, *, xi=None, polarization="u") -> Array:
    """``(n_angles, n_wl)`` emissivity towards the front: ``1 - R - T``. Mark thick substrates as incoherent. Pure."""
    return spectrum(stack, wavelengths, angles, xi=xi, polarization=polarization).A


@partial(jax.jit, static_argnames=("n_quad", "polarization"))
def hemispherical_emissivity(stack: Stack, wavelengths, *, n_quad: int = 24, polarization="u", medium_index=1.0) -> Array:
    """``(n_wl,)`` emissivity averaged over the hemisphere with the cosine law. Pure; ``n_quad`` is static."""
    quad = diffuse_quadrature(n_quad)
    pair = spectrum(stack, wavelengths, xi=quad.xi * medium_index, polarization="both")
    if polarization == "u":
        return quad.w_s @ pair.s.A + quad.w_p @ pair.p.A
    if polarization in ("s", "p"):
        w = getattr(quad, f"w_{polarization}")
        return w @ getattr(pair, polarization).A / jnp.sum(w)
    raise ValueError(f"polarization must be 's', 'p' or 'u', got {polarization!r}")


def _trapezoid(y, x):
    return jnp.trapezoid(y, x, axis=-1)


def emitted_power(eps_h, wavelengths, temperature) -> Array:
    """Power in W/m^2 that a surface with hemispherical emissivity ``eps_h (..., n_wl)`` radiates on this grid. Pure."""
    um = jnp.asarray(wavelengths) * 1e6
    return np.pi * 1e-6 * _trapezoid(eps_h * planck_radiance_wl(wavelengths, temperature), um)


def band_emissivity(eps, wavelengths, temperature, *, band=None) -> Array:
    """Mean of ``eps (..., n_wl)`` weighted with the black-body spectrum, over the grid or a ``band`` in metres. Pure."""
    wl = jnp.asarray(wavelengths)
    B = planck_radiance_wl(wl, temperature)
    if band is not None:
        B = jnp.where((wl >= band[0]) & (wl <= band[1]), B, 0)
    um = wl * 1e6
    return _trapezoid(eps * B, um) / _trapezoid(B, um)


def check_planck_coverage(wavelengths, temperature, *, min_fraction: float = 0.99) -> None:
    """Raise if the grid misses more than ``1 - min_fraction`` of the thermal radiation (host side)."""
    wl = np.asarray(wavelengths, float)
    part = float(planck_band_fraction(wl.min(), wl.max(), float(temperature)))
    if part < min_fraction:
        raise ValueError(
            f"the grid {wl.min() * 1e6:.2f} to {wl.max() * 1e6:.2f} um holds {part:.1%} of the radiation at {float(temperature):g} K; "
            f"{min_fraction:.0%} is required. Extend the material data; do not extrapolate them silently."
        )

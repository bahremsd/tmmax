"""Radiative cooling: the heat balance of a surface under the open sky.

``P_net = P_rad(T) - P_atm(T_amb) - P_sun - h_c (T_amb - T)`` in W/m^2, positive when the surface loses heat (Raman et al., Nature 515, 540, 2014).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ..measurement.cone import diffuse_quadrature
from ..spectra import am15g, spectral_weights
from ..spectra.atmosphere import AtmosphereTable, atmospheric_emissivity, transmittance_at
from ..stack import Stack
from .emissivity import band_emissivity, directional_emissivity, emitted_power

__all__ = [
    "CoolingPower",
    "CoolingSetup",
    "cooling_power",
    "cooling_power_of_stack",
    "cooling_setup",
    "equilibrium_temperature",
    "window_emissivity",
]


class CoolingSetup(NamedTuple):
    """Grid, directions, sky and sun."""

    wavelengths: Array  # (n_wl,)
    xi: Array  # (n_quad,) sin(angle)
    w_theta: Array  # (n_quad,) weights with sum 1
    eps_atm: Array  # (n_quad, n_wl)
    solar: Array  # (n_wl,) absorbed solar power = sum(solar * emissivity)


class CoolingPower(NamedTuple):
    """Terms of the balance in W/m^2."""

    P_rad: Array
    P_atm: Array
    P_sun: Array
    P_nonrad: Array
    P_net: Array


def cooling_setup(wavelengths, *, t_atm, solar="am15g", solar_cos=1.0, n_quad: int = 16) -> CoolingSetup:
    """Prepare a calculation (host side).

    ``t_atm``: zenith transmittance as an ``AtmosphereTable`` or an array on the grid. ``solar``: ``"am15g"``, ``None`` for the night, or
    ``(wavelength_m, irradiance)``. One grid serves both the sun and the infrared, so it may be non-uniform.
    """
    wl = np.asarray(wavelengths, float)
    quad = diffuse_quadrature(n_quad)
    mu = np.sqrt(1 - np.asarray(quad.xi, float) ** 2)
    t = transmittance_at(t_atm, wl) if isinstance(t_atm, AtmosphereTable) else jnp.broadcast_to(jnp.asarray(t_atm, float), wl.shape)
    if solar is None:
        sun = np.zeros(wl.size)
    else:
        table = tuple(am15g()) if isinstance(solar, str) else solar
        sun = spectral_weights(wl, tuple(np.asarray(v, float) for v in table)) * solar_cos
    dtype = jnp.result_type(float)
    return CoolingSetup(
        jnp.asarray(wl, dtype),
        jnp.asarray(quad.xi, dtype),
        jnp.asarray(quad.w_s + quad.w_p, dtype),
        atmospheric_emissivity(t, jnp.asarray(mu, dtype)),
        jnp.asarray(sun, dtype),
    )


def cooling_power(eps_dir, eps_sun, setup: CoolingSetup, T, T_amb, *, h_c=0.0) -> CoolingPower:
    """Heat balance from emissivities ``eps_dir (n_quad, n_wl)`` and ``eps_sun (n_wl,)`` (towards the sun). Pure; measured data work too."""
    eps_h = setup.w_theta @ eps_dir
    P_rad = emitted_power(eps_h, setup.wavelengths, T)
    P_atm = emitted_power(setup.w_theta @ (eps_dir * setup.eps_atm), setup.wavelengths, T_amb)
    P_sun = jnp.sum(setup.solar * eps_sun)
    P_nonrad = h_c * (T_amb - T)
    return CoolingPower(P_rad, P_atm, P_sun, P_nonrad, P_rad - P_atm - P_sun - P_nonrad)


def equilibrium_temperature(eps_dir, eps_sun, setup: CoolingSetup, T_amb, *, h_c=0.0, bracket=(100.0, 500.0), n_iter: int = 60) -> Array:
    """Temperature in kelvin where ``P_net = 0``, by bisection; differentiable through the implicit function theorem. Pure."""
    net = lambda T, args: cooling_power(args[0], args[1], args[2], T, args[3], h_c=args[4]).P_net  # noqa: E731
    args = eps_dir, eps_sun, setup, jnp.asarray(T_amb, float), jnp.asarray(h_c, float)
    fixed = lax.stop_gradient(args)

    def halve(limits, _):
        lo, hi = limits
        mid = (lo + hi) / 2
        hot = net(mid, fixed) > 0
        return (jnp.where(hot, lo, mid), jnp.where(hot, mid, hi)), None

    lo, hi = (jnp.asarray(b, jnp.result_type(float)) for b in bracket)
    (lo, hi), _ = lax.scan(halve, (lo, hi), None, length=n_iter)
    T = lax.stop_gradient((lo + hi) / 2)
    slope = lax.stop_gradient(jax.grad(net)(T, fixed))
    value = net(T, args)
    return T - (value - lax.stop_gradient(value)) / slope


def window_emissivity(eps_h, wavelengths, *, band=(8e-6, 13e-6), T=300.0, weighting="planck") -> Array:
    """Mean emissivity in the atmospheric window, weighted with the black-body spectrum or ``"flat"``. Pure."""
    if weighting == "planck":
        return band_emissivity(eps_h, wavelengths, T, band=band)
    if weighting == "flat":
        wl = jnp.asarray(wavelengths) * 1e6
        w = jnp.where((wl >= band[0] * 1e6) & (wl <= band[1] * 1e6), 1.0, 0.0)
        return jnp.trapezoid(eps_h * w, wl) / jnp.trapezoid(w, wl)
    raise ValueError(f"weighting must be 'planck' or 'flat', got {weighting!r}")


def cooling_power_of_stack(stack: Stack, setup: CoolingSetup, T, T_amb, *, theta_sun=0.0, h_c=0.0) -> CoolingPower:
    """:func:`cooling_power` with the emissivity calculated from a stack. Pure."""
    eps_dir = directional_emissivity(stack, setup.wavelengths, xi=setup.xi)
    eps_sun = directional_emissivity(stack, setup.wavelengths, jnp.atleast_1d(jnp.asarray(theta_sun)))[0]
    return cooling_power(eps_dir, eps_sun, setup, T, T_amb, h_c=h_c)

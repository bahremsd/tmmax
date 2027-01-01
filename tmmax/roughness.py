"""Scatter from rough interfaces. Pass ``interface_fn=rough_coefficients, interface_params=RoughParams(sigma)`` to :func:`tmmax.spectrum`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from .core.interfaces import RoughParams, rough_coefficients

__all__ = ["RoughParams", "check_roughness", "rough_coefficients", "tis_estimate"]


def tis_estimate(R0, sigma, wavelength, theta=0.0, *, n_incident=1.0) -> Array:
    """Total integrated scatter of one surface, ``R0 [1 - exp(-(4 pi sigma n cos(theta) / lambda)^2)]`` (H. Davies, 1954). Pure."""
    x = 4 * np.pi * jnp.asarray(sigma) * n_incident * jnp.cos(theta) / jnp.asarray(wavelength)
    return R0 * -jnp.expm1(-(x**2))


def check_roughness(sigma, wavelength, thickness=None, *, n_max=1.0) -> list[str]:
    """Reasons why a roughness is outside the theory (host side): it needs heights well below the wavelength and the layer thickness."""
    sigma = np.atleast_1d(np.asarray(sigma, float))
    out = []
    x = 2 * np.pi * n_max * sigma.max() / np.min(np.asarray(wavelength, float))
    if x > 0.3:
        out.append(f"k sigma reaches {x:.2f}; above 0.3 use graded_interface or a roughness_layer")
    if thickness is not None:
        d = np.asarray(thickness, float)
        side = np.minimum(np.concatenate([[np.inf], d]), np.concatenate([d, [np.inf]]))
        for j in np.flatnonzero(np.broadcast_to(sigma, side.shape) > side / 3):
            out.append(f"interface {j}: the roughness is not small compared with the next layer")
    return out

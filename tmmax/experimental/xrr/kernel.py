"""Reflectivity from scattering length densities (SLD).

``sld = re + i im`` in 1/angstrom^2 with ``im >= 0`` for absorption, ``q = 4 pi sin(alpha) / wavelength`` in 1/angstrom, lengths in angstrom. Working with
``k_j = sqrt((q/2)^2 - 4 pi (sld_j - sld_0))`` avoids the difference between 1 and an index that is almost 1. Use double precision.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...core.coherent import _solve_pol
from ...core.interfaces import InterfaceCoeffs, RoughParams, rough_coefficients

__all__ = [
    "angle_from_q",
    "check_xrr_stack",
    "critical_q",
    "delta_beta_from_sld",
    "q_from_angle",
    "reflectivity",
    "reflectivity_amplitude",
    "sld_from_delta_beta",
]


def _wavevectors(q, sld):
    # the sign of the imaginary part follows exp(-i w t), where absorption means Im(k^2) > 0
    k2 = (q / 2) ** 2 - 4 * jnp.pi * jnp.conj(sld - sld[0])
    k = jnp.sqrt(k2 + 0j)
    return jnp.where(jnp.imag(k) < 0, -k, k)


def _parratt_coefficients(n_i, n_j, q_i, q_j, k0, params, *, polarization) -> InterfaceCoeffs:
    """Roughness on ``r`` only and ``t t' = 1 - r^2``: Parratt's recursion, and the Abeles matrices of the X-ray programs."""
    r = rough_coefficients(n_i, n_j, q_i, q_j, k0, params, polarization=polarization).r_ij
    return InterfaceCoeffs(r, 1 + r, -r, 1 - r)


@partial(jax.jit, static_argnames=("model",))
def reflectivity_amplitude(q, sld, thickness, roughness=None, *, model: str = "nevot_croce") -> Array:
    """Complex amplitude ``(n_q,)`` for a beam from above.

    ``sld (N+2,)`` lists the media from the beam side, ``thickness (N,)`` the layers and ``roughness (N+1,)`` the rms roughness of every interface. The
    recursion of L. G. Parratt, Phys. Rev. 95, 359 (1954), with Nevot-Croce or Debye-Waller factors on the reflection amplitudes.
    """
    sld = jnp.asarray(sld) + 0j
    d = jnp.asarray(thickness, jnp.real(sld).dtype)
    sigma = jnp.zeros(d.shape[0] + 1, d.dtype) if roughness is None else jnp.asarray(roughness, d.dtype)
    params, one = RoughParams(sigma, model), jnp.ones_like(sld)

    def point(q):
        k = _wavevectors(q, sld)
        phase = jnp.exp(1j * k[1:-1] * d)
        return _solve_pol(one, k, 1.0, phase, "s", frozenset({"rt"}), _parratt_coefficients, params, False).r

    return jax.vmap(point)(jnp.asarray(q, d.dtype))


def reflectivity(q, sld, thickness, roughness=None, *, model: str = "nevot_croce") -> Array:
    """``|r|^2``; see :func:`reflectivity_amplitude`."""
    return jnp.abs(reflectivity_amplitude(q, sld, thickness, roughness, model=model)) ** 2


def q_from_angle(alpha, wavelength) -> Array:
    """Momentum transfer of the grazing angle ``alpha`` (radians, from the surface)."""
    return 4 * jnp.pi * jnp.sin(alpha) / wavelength


def angle_from_q(q, wavelength) -> Array:
    """Grazing angle (radians) of the momentum transfer ``q``."""
    return jnp.arcsin(jnp.asarray(q) * wavelength / (4 * jnp.pi))


def critical_q(delta_sld) -> Array:
    """Edge of total reflection for a step ``delta_sld`` of the real SLD."""
    return 4 * jnp.sqrt(jnp.pi * jnp.asarray(delta_sld))


def sld_from_delta_beta(delta, beta, wavelength) -> Array:
    """SLD of the X-ray index ``n = 1 - delta + i beta``."""
    return 2 * jnp.pi / wavelength**2 * (jnp.asarray(delta) + 1j * jnp.asarray(beta))


def delta_beta_from_sld(sld, wavelength) -> tuple[Array, Array]:
    """``(delta, beta)`` of the X-ray index ``1 - delta + i beta``."""
    scale = wavelength**2 / (2 * jnp.pi)
    return jnp.real(sld) * scale, jnp.imag(sld) * scale


def check_xrr_stack(q, sld, thickness, roughness=None) -> list[str]:
    """Likely mistakes in words (host side)."""
    out = []
    q, sld, d = np.asarray(q), np.asarray(sld), np.asarray(thickness)
    if not jax.config.jax_enable_x64:
        out.append("reflectivity spans many decades: switch on jax_enable_x64")
    if (q <= 0).any():
        out.append("q must be positive")
    if np.abs(sld).max() > 1e-2:
        out.append("the SLD looks like 1e-6 / angstrom^2; multiply it by 1e-6")
    if (sld.imag < 0).any():
        out.append("a negative imaginary SLD amplifies; absorption is positive")
    if d.size and d.max() < 0.1:
        out.append("thicknesses are angstrom here, not nm or metres")
    if roughness is not None and d.size:
        s = np.asarray(roughness)
        if (np.maximum(s[:-1], s[1:]) > d / 2).any():
            out.append("a roughness above half the layer thickness is outside the model")
    return out

"""Dispersion formulas: plain arrays in, plain arrays out.

Conventions: ``N = n + i k``, ``eps = N^2``, time factor ``exp(-i w t)``; a passive medium has ``Im eps >= 0``.
``lam_um`` is the vacuum wavelength in micrometres and ``E`` the photon energy in eV. Oscillator parameters
have shape ``(n_osc,)`` and are summed; ``n_osc = 0`` is allowed.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

__all__ = ["eps_drude_lorentz", "eps_sellmeier", "eps_tauc_lorentz", "eps_to_nk", "nk_cauchy"]

_MAX_EXPONENT = 60.0  # keeps the Urbach tail finite in float32


def eps_to_nk(eps: Array) -> Array:
    """``sqrt(eps)`` on the branch with ``k >= 0``. Finite for metals (``eps < 0``)."""
    index = jnp.sqrt(jnp.asarray(eps) + 0j)
    return jnp.where(jnp.imag(index) < 0, -index, index)


def nk_cauchy(lam_um, E, a, b_um2, c_um4, k_amp, k_decay_per_eV, k_edge_eV) -> Array:
    """``n = A + B/lam^2 + C/lam^4`` with an Urbach tail ``k = k_amp exp(k_decay (E - k_edge))``."""
    s = 1 / (lam_um * lam_um)
    n = a + s * (b_um2 + s * c_um4)
    return n + 1j * k_amp * jnp.exp(jnp.minimum(k_decay_per_eV * (E - k_edge_eV), _MAX_EXPONENT))


def eps_sellmeier(lam_um, b, c_um2, offset) -> Array:
    """``n^2 = 1 + offset + sum B lam^2 / (lam^2 - C)``."""
    l2 = jnp.asarray(lam_um)[..., None] ** 2
    return 1 + offset + jnp.sum(jnp.asarray(b) * l2 / (l2 - jnp.asarray(c_um2)), axis=-1)


def eps_drude_lorentz(E, eps_inf, plasma_eV, gamma_drude_eV, amp_eV2, e0_eV, gamma_eV) -> Array:
    """``eps_inf - Ep^2/(E^2 + i G E) + sum A / (E0^2 - E^2 - i G E)``."""
    E = jnp.asarray(E)
    x = E[..., None]
    drude = plasma_eV**2 / (E * E + 1j * gamma_drude_eV * E)
    lorentz = jnp.asarray(amp_eV2) / (jnp.asarray(e0_eV) ** 2 - x * x - 1j * jnp.asarray(gamma_eV) * x)
    return eps_inf - drude + jnp.sum(lorentz, axis=-1)


def _xlogx(d, power):
    """``d^power log|d|`` with value and gradient 0 at ``d = 0`` (``power >= 2``)."""
    zero = d == 0
    safe = jnp.where(zero, 1, d)
    return jnp.where(zero, 0, safe**power * jnp.log(jnp.abs(safe)))


def eps_tauc_lorentz(E, eps_inf, eg, a, e0, c) -> Array:
    """Tauc-Lorentz model (Jellison and Modine, Appl. Phys. Lett. 69, 371 (1996), erratum 69, 2137).

    All oscillators share the gap ``eg``. Needs ``c < 2 e0``. The real part is the closed Kramers-Kronig
    transform; it is finite, with a finite gradient, at ``E = eg``.
    """
    E = jnp.asarray(E)[..., None]
    a, e0, c = map(jnp.asarray, (a, e0, c))
    above = E > eg
    eps2 = a * e0 * c * (E - eg) ** 2 / (E * ((E * E - e0 * e0) ** 2 + (c * E) ** 2))
    eps2 = jnp.where(above, eps2, 0)

    alpha = jnp.sqrt(4 * e0 * e0 - c * c)
    gamma2 = e0 * e0 - c * c / 2
    zeta4 = (E * E - gamma2) ** 2 + (alpha * c) ** 2 / 4
    a_ln = (eg**2 - e0**2) * E * E + (eg * c) ** 2 - e0**2 * (e0**2 + 3 * eg**2)
    a_atan = (E * E - e0**2) * (e0**2 + eg**2) + (eg * c) ** 2
    scale = a / (jnp.pi * zeta4)
    t1 = c * a_ln / (2 * alpha * e0) * jnp.log((e0**2 + eg**2 + alpha * eg) / (e0**2 + eg**2 - alpha * eg))
    t2 = -a_atan / e0 * (jnp.pi - jnp.arctan((2 * eg + alpha) / c) + jnp.arctan((alpha - 2 * eg) / c))
    t3 = 2 * e0 / alpha * eg * (E * E - gamma2) * (jnp.pi + 2 * jnp.arctan(2 * (gamma2 - eg**2) / (alpha * c)))
    # The two logarithmic terms of the paper, merged so that log|E - eg| is multiplied by (E - eg)^2.
    d = E - eg
    logs = -_xlogx(d, 2) / E + (E + eg) ** 2 / E * jnp.log(E + eg) - eg * jnp.log((e0**2 - eg**2) ** 2 + (eg * c) ** 2)
    t4 = e0 * c * logs
    return eps_inf + jnp.sum(scale * (t1 + t2 + t3 + t4) + 1j * eps2, axis=-1)

"""Pseudo-dielectric function: the sample read as a bare, isotropic substrate."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..materials.dispersion import eps_to_nk

__all__ = ["pseudo_dielectric", "pseudo_nk", "substrate_rho"]


def pseudo_dielectric(ratio, theta, *, n_ambient=1.0) -> Array:
    """Apparent ``eps1 + i eps2`` from ``rho = r_p / r_s`` at the angle ``theta`` (radians, broadcast against ``ratio``).

    Give ``rho`` in the tmmax convention (``rho_from_psi_delta``); its complex conjugate flips the sign of ``eps2``.
    """
    s2 = jnp.sin(theta) ** 2
    f = (1 - ratio) / (1 + ratio)
    return n_ambient**2 * s2 * (1 + jnp.tan(theta) ** 2 * f * f)


def pseudo_nk(ratio, theta, *, n_ambient=1.0) -> Array:
    """Apparent index ``n + i k`` with ``k >= 0``."""
    return eps_to_nk(pseudo_dielectric(ratio, theta, n_ambient=n_ambient))


def substrate_rho(eps, theta, *, n_ambient=1.0) -> Array:
    """``rho`` of a bare substrate with dielectric function ``eps``."""
    t = jnp.sin(theta) * jnp.tan(theta)
    q = eps_to_nk(jnp.asarray(eps) / n_ambient**2 - jnp.sin(theta) ** 2)
    return (t - q) / (t + q)

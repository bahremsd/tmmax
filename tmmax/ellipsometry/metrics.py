"""Fit metrics of ellipsometry (pure)."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from .conventions import circular_diff
from .quantities import NCS, PsiDelta

__all__ = ["chi2_psi_delta", "ncs_sigma", "woollam_mse"]


def woollam_mse(model: NCS, data: NCS, n_params: int) -> Array:
    """``1000 sqrt(sum of squared N, C, S differences / (3 n - m))`` for ``n`` points and ``m`` parameters.

    This is the common definition with N, C, S. The exact scaling inside vendor software is not public; compare with care.
    """
    total = sum(jnp.sum((jnp.asarray(a) - b) ** 2) for a, b in zip(model, data))
    return 1000 * jnp.sqrt(total / (3 * jnp.size(model.N) - n_params))


def chi2_psi_delta(model: PsiDelta, data: PsiDelta, sigma_psi, sigma_delta) -> Array:
    """Chi-square on Psi and Delta with the Delta difference taken on the circle."""
    psi = (jnp.asarray(model.psi) - data.psi) / sigma_psi
    return jnp.sum(psi**2) + jnp.sum((circular_diff(model.delta, data.delta) / sigma_delta) ** 2)


def ncs_sigma(psi, delta, sigma_psi, sigma_delta) -> NCS:
    """Standard deviations of N, C, S from those of Psi and Delta (first order, independent errors)."""
    s2, c2, sd, cd = jnp.sin(2 * psi), jnp.cos(2 * psi), jnp.sin(delta), jnp.cos(delta)
    dp, dd = 2 * jnp.asarray(sigma_psi), jnp.asarray(sigma_delta)
    return NCS(jnp.abs(s2) * dp, jnp.hypot(c2 * cd * dp, s2 * sd * dd), jnp.hypot(c2 * sd * dp, s2 * cd * dd))

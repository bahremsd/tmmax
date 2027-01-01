"""Goodness of fit and model selection (pure)."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

__all__ = ["InfoCriteria", "chi2", "information_criteria", "information_criteria_of", "reduced_chi2", "rmse"]


class InfoCriteria(NamedTuple):
    """Lower is better. Only differences between models fitted to the same data mean something."""

    aic: Array
    aicc: Array
    bic: Array


def chi2(residuals) -> Array:
    """Sum of squares of weighted residuals."""
    return jnp.sum(jnp.square(residuals))


def reduced_chi2(residuals, n_params) -> Array:
    """``chi2 / (N - M)``: about 1 when the model is right and ``sigma`` is honest."""
    return chi2(residuals) / (jnp.size(residuals) - n_params)


def rmse(residuals) -> Array:
    """Root mean square."""
    return jnp.sqrt(jnp.mean(jnp.square(residuals)))


def information_criteria(chi2_value, n_data: int, n_params: int, *, sigma_known: bool) -> InfoCriteria:
    """AIC, AICc and BIC for Gaussian errors. ``sigma_known=False`` estimates one common scale from the data."""
    value = jnp.asarray(chi2_value)
    fit = value if sigma_known else n_data * jnp.log(value / n_data)
    aic = fit + 2 * n_params
    small = n_data - n_params - 1
    aicc = aic + (2 * n_params * (n_params + 1) / small if small > 0 else jnp.inf)
    return InfoCriteria(aic, aicc, fit + n_params * jnp.log(n_data))


def information_criteria_of(result, *, sigma_known: bool) -> InfoCriteria:
    """:func:`information_criteria` of a ``FitResult``."""
    n_params = result.space.n_free
    return information_criteria(result.opt.value, int(result.cov.dof) + n_params, n_params, sigma_known=sigma_known)

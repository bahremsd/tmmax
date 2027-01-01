"""Standard deviations for the residuals."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

__all__ = ["sigma_absolute", "sigma_relative"]


def sigma_absolute(y, sigma) -> Array:
    """The same ``sigma`` for every point."""
    y = jnp.asarray(y)
    return jnp.broadcast_to(jnp.asarray(sigma, y.dtype), y.shape)


def sigma_relative(y, relative, floor=1e-3) -> Array:
    """``sqrt((relative |y|)^2 + floor^2)``: photometric error plus a noise floor."""
    return jnp.hypot(relative * jnp.asarray(y), floor)

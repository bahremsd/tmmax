"""Angle ranges and the conversion to other codes.

tmmax: time factor ``exp(-i w t)``, ``N = n + i k``, ``r_p = -r_s`` at normal incidence and
``rho = r_p / r_s = tan(Psi) exp(-i Delta)`` with ``Delta`` in ``[0, 2 pi)``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["circular_diff", "delta_from_byrnes", "delta_to_byrnes", "to_degrees", "wrap_delta"]


def wrap_delta(delta, delta_range: str = "0_2pi") -> Array:
    """Wrap an angle to ``[0, 2 pi)`` or, with ``"-pi_pi"``, to ``(-pi, pi]``."""
    delta = jnp.asarray(delta)
    if delta_range == "0_2pi":
        out = jnp.mod(delta, 2 * jnp.pi)
        return jnp.where(out >= 2 * np.pi, jnp.zeros_like(out), out)  # -1e-9 rounds up to 2 pi in float32
    if delta_range == "-pi_pi":
        return jnp.pi - jnp.mod(jnp.pi - delta, 2 * jnp.pi)
    raise ValueError(f"delta_range must be '0_2pi' or '-pi_pi', got {delta_range!r}")


def delta_from_byrnes(delta_b) -> Array:
    """``Delta`` of Byrnes' ``tmm.ellips`` (``angle(-r_p/r_s)``) to the tmmax convention: ``pi - Delta_B``."""
    return wrap_delta(jnp.pi - jnp.asarray(delta_b))


def delta_to_byrnes(delta) -> Array:
    """tmmax ``Delta`` to Byrnes' range ``(-pi, pi]``."""
    return wrap_delta(jnp.pi - jnp.asarray(delta), "-pi_pi")


def circular_diff(a, b) -> Array:
    """``a - b`` on the circle, in ``[-pi, pi)``."""
    return jnp.mod(jnp.asarray(a) - b + jnp.pi, 2 * jnp.pi) - jnp.pi


def to_degrees(x):
    """Every array of a tuple, or one array, in degrees."""
    return jax.tree_util.tree_map(jnp.rad2deg, x)

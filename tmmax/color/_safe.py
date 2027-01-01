"""Square roots and angles whose gradient is 0 where it does not exist."""

import jax.numpy as jnp
import numpy as np

__all__ = ["hue_deg", "hypot", "safe_div", "safe_sqrt", "wrap_deg"]


def safe_sqrt(x):
    ok = x > 0
    return jnp.where(ok, jnp.sqrt(jnp.where(ok, x, 1)), 0)


def safe_div(a, b, fallback=0.0):
    ok = b != 0
    return jnp.where(ok, a / jnp.where(ok, b, 1), fallback)


def hypot(a, b):
    return safe_sqrt(a * a + b * b)


def hue_deg(a, b):
    """Angle in ``[0, 360)`` degrees; 0 for a neutral colour."""
    ok = (a != 0) | (b != 0)
    h = jnp.arctan2(jnp.where(ok, b, 0), jnp.where(ok, a, 1)) * (180 / np.pi)
    h = jnp.where(h < 0, h + 360, h)
    return jnp.where(h >= 360, 0, h)


def wrap_deg(h):
    """Smallest signed difference of two angles in degrees, ``[-180, 180)``."""
    return jnp.mod(h + 180, 360) - 180

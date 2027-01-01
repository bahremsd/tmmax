"""Colour spaces. XYZ is on the 0 to 100 scale, hue in degrees; the last axis has length 3. Pure."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from ._safe import hue_deg, hypot, safe_div

__all__ = [
    "LCh_to_Lab",
    "Lab_to_LCh",
    "Lab_to_XYZ",
    "XYZ_to_Lab",
    "XYZ_to_Luv",
    "XYZ_to_uv_prime",
    "XYZ_to_xyY",
    "xyY_to_XYZ",
]

_EPS, _KAPPA = 216 / 24389, 24389 / 27


def _split(x):
    x = jnp.asarray(x)
    return x[..., 0], x[..., 1], x[..., 2]


def _join(*parts):
    return jnp.stack(jnp.broadcast_arrays(*parts), -1)


def XYZ_to_xyY(XYZ, *, fallback_xy=(1 / 3, 1 / 3)) -> Array:
    """Chromaticity ``x, y`` and ``Y``. Black has no chromaticity and gets ``fallback_xy``."""
    X, Y, Z = _split(XYZ)
    total = X + Y + Z
    return _join(safe_div(X, total, fallback_xy[0]), safe_div(Y, total, fallback_xy[1]), Y)


def xyY_to_XYZ(xyY) -> Array:
    """Inverse of :func:`XYZ_to_xyY`."""
    x, y, Y = _split(xyY)
    return _join(safe_div(x * Y, y), Y, safe_div((1 - x - y) * Y, y))


def XYZ_to_uv_prime(XYZ) -> Array:
    """CIE 1976 ``u', v'``, ``(..., 2)``."""
    X, Y, Z = _split(XYZ)
    total = X + 15 * Y + 3 * Z
    return jnp.stack([safe_div(4 * X, total), safe_div(9 * Y, total)], -1)


def _f(t):
    big = t > _EPS
    return jnp.where(big, jnp.cbrt(jnp.where(big, t, 1)), (_KAPPA * t + 16) / 116)


def _f_inv(f):
    cube = f**3
    return jnp.where(cube > _EPS, cube, (116 * f - 16) / _KAPPA)


def XYZ_to_Lab(XYZ, white_XYZ) -> Array:
    """CIELAB for the given white."""
    fx, fy, fz = _split(_f(jnp.asarray(XYZ) / jnp.asarray(white_XYZ)))
    return _join(116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def Lab_to_XYZ(Lab, white_XYZ) -> Array:
    """Inverse of :func:`XYZ_to_Lab`."""
    L, a, b = _split(Lab)
    fy = (L + 16) / 116
    return _f_inv(_join(fy + a / 500, fy, fy - b / 200)) * jnp.asarray(white_XYZ)


def Lab_to_LCh(Lab) -> Array:
    """Lightness, chroma and hue angle in ``[0, 360)`` degrees; a neutral colour has hue 0."""
    L, a, b = _split(Lab)
    return _join(L, hypot(a, b), hue_deg(a, b))


def LCh_to_Lab(LCh) -> Array:
    """Inverse of :func:`Lab_to_LCh`."""
    L, C, h = _split(LCh)
    h = h * (np.pi / 180)
    return _join(L, C * jnp.cos(h), C * jnp.sin(h))


def XYZ_to_Luv(XYZ, white_XYZ) -> Array:
    """CIELUV for the given white."""
    white = jnp.asarray(white_XYZ)
    L = 116 * _f(jnp.asarray(XYZ)[..., 1] / white[..., 1]) - 16
    d = XYZ_to_uv_prime(XYZ) - XYZ_to_uv_prime(white)
    lit = jnp.asarray(XYZ)[..., 1] > 0
    return _join(L, jnp.where(lit, 13 * L * d[..., 0], 0), jnp.where(lit, 13 * L * d[..., 1], 0))

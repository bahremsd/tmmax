"""Colours for a screen. A screen cannot show every colour; ``in_gamut`` and ``display_error`` tell when it lies."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from .adaptation import adaptation_matrix
from .difference import delta_E2000
from .spaces import XYZ_to_Lab

__all__ = ["RGBResult", "RGB_to_XYZ", "XYZ_to_RGB", "display_error", "normalise_brightness", "rgb_to_hex"]

_D65 = (0.3127, 0.3290)
_PRIMARIES = {
    "sRGB": ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)),
    "Display P3": ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
    "Adobe RGB": ((0.64, 0.33), (0.21, 0.71), (0.15, 0.06)),
    "Rec. 2020": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
}


class RGBResult(NamedTuple):
    """``rgb`` is encoded for the screen; ``rgb_linear`` is the light before the gamut was handled."""

    rgb: Array
    rgb_linear: Array
    in_gamut: Array


def _white(xy):
    return np.array([xy[0] / xy[1], 1.0, (1 - xy[0] - xy[1]) / xy[1]])


def _matrix(space):
    if space not in _PRIMARIES:
        raise ValueError(f"space must be one of {list(_PRIMARIES)}, got {space!r}")
    P = np.stack([_white(xy) for xy in _PRIMARIES[space]], 1)
    return P * np.linalg.solve(P, _white(_D65))  # linear RGB to XYZ with Y = 1


def _encode(x, space):
    if space == "Adobe RGB":
        return jnp.sign(x) * jnp.abs(x) ** (256 / 563)
    a, b, power, slope = (1.09929682680944, 0.018053968510807, 0.45, 4.5) if space == "Rec. 2020" else (1.055, 0.0031308, 1 / 2.4, 12.92)
    big = x > b
    return jnp.where(big, a * jnp.where(big, x, 1) ** power - (a - 1), slope * x)


def _decode(v, space):
    if space == "Adobe RGB":
        return jnp.sign(v) * jnp.abs(v) ** (563 / 256)
    a, b, power, slope = (1.09929682680944, 0.018053968510807, 0.45, 4.5) if space == "Rec. 2020" else (1.055, 0.0031308, 1 / 2.4, 12.92)
    big = v > slope * b
    return jnp.where(big, (jnp.where(big, v, 1) + a - 1) ** (1 / power) / a ** (1 / power), v / slope)


def normalise_brightness(XYZ, mode: str, *, y_ref=100.0) -> Array:
    """Scale XYZ to 0 to 1: ``"absolute"`` divides by ``y_ref``, ``"max"`` by the largest Y of all colours, ``"Y"`` gives every colour ``Y = 0.5``."""
    XYZ = jnp.asarray(XYZ)
    Y = XYZ[..., 1:2]
    if mode == "absolute":
        return XYZ / y_ref
    if mode == "max":
        top = jnp.max(Y)
        return XYZ / jnp.where(top > 0, top, 1)
    if mode == "Y":
        return 0.5 * XYZ / jnp.where(Y > 0, Y, 1)
    raise ValueError(f"normalization must be 'absolute', 'max' or 'Y', got {mode!r}")


def _to_gamut(x, luminance, gamut):
    if gamut == "none":
        return x
    if gamut == "clip":
        return jnp.clip(x, 0, 1)
    if gamut == "scale":
        lifted = jnp.maximum(x, 0)
        return lifted / jnp.maximum(jnp.max(lifted, -1, keepdims=True), 1)
    if gamut == "desaturate":  # mix with the grey of the same luminance until every channel fits
        grey = jnp.clip(luminance, 0, 1)
        d = x - grey
        room = jnp.where(d > 0, 1 - grey, grey)
        t = jnp.min(jnp.where(jnp.abs(d) > room, room / jnp.where(d != 0, jnp.abs(d), 1), 1), -1, keepdims=True)
        return jnp.clip(grey + t * d, 0, 1)
    raise ValueError(f"gamut must be 'desaturate', 'clip', 'scale' or 'none', got {gamut!r}")


def XYZ_to_RGB(
    XYZ, *, space="sRGB", gamut="desaturate", adaptation="bradford", source_white_XYZ=None, normalization="absolute", y_ref=100.0
) -> RGBResult:
    """Encoded RGB of XYZ colours (0 to 100). Pure.

    ``source_white_XYZ`` is the white of the light source (``weights.white_XYZ``); the colour is adapted from it to the D65 white of the screen.
    ``adaptation=None`` skips that. ``gamut``: ``"desaturate"`` keeps the lightness, ``"clip"`` cuts channels, ``"scale"`` keeps their ratio, ``"none"``.
    """
    if adaptation is not None and source_white_XYZ is None:
        raise TypeError("pass source_white_XYZ=weights.white_XYZ, or adaptation=None for colours that are already relative to D65")
    XYZ = normalise_brightness(XYZ, normalization, y_ref=y_ref)
    if adaptation is not None:
        XYZ = XYZ @ adaptation_matrix(jnp.asarray(source_white_XYZ) / 100, _white(_D65), method=adaptation).T
    M = _matrix(space)
    linear = XYZ @ np.linalg.inv(M).T
    tol = 1e-5
    inside = jnp.all((linear >= -tol) & (linear <= 1 + tol), -1)
    return RGBResult(_encode(_to_gamut(linear, linear @ M[1][:, None], gamut), space), linear, inside)


def RGB_to_XYZ(rgb, *, space="sRGB") -> Array:
    """Encoded RGB to XYZ (0 to 100) relative to D65. Pure."""
    return 100 * _decode(jnp.asarray(rgb), space) @ _matrix(space).T


def display_error(XYZ, rgb_result: RGBResult, *, space="sRGB", source_white_XYZ=None) -> Array:
    """CIEDE2000 between the true colour and the colour on the screen. Pure."""
    white = 100 * _white(_D65)
    if source_white_XYZ is not None:
        XYZ = jnp.asarray(XYZ) @ adaptation_matrix(source_white_XYZ, white).T
    return delta_E2000(XYZ_to_Lab(XYZ, white), XYZ_to_Lab(RGB_to_XYZ(rgb_result.rgb, space=space), white))


def rgb_to_hex(rgb) -> list[str]:
    """``"#rrggbb"`` strings for a list of encoded colours ``(n, 3)`` (host side)."""
    values = np.round(255 * np.clip(np.atleast_2d(np.asarray(rgb, float)), 0, 1)).astype(int).reshape(-1, 3)
    return ["#%02x%02x%02x" % tuple(v) for v in values]

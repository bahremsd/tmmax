"""The colour of a multilayer."""

from __future__ import annotations

import warnings
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import spectrum
from ..core.types import PolPair
from ..spectra import uniform_grid
from ..stack import Stack, reverse_stack
from ..validate import MaterialRangeWarning, range_messages
from .rgb import XYZ_to_RGB
from .spaces import Lab_to_LCh, XYZ_to_Lab, XYZ_to_xyY
from .weights import ColorimetricWeights, make_colorimetric_weights, spectrum_to_XYZ

__all__ = [
    "ColorRangeWarning",
    "ColorResult",
    "check_color_range",
    "color_of",
    "color_report",
    "color_setup",
    "spectrum_to_color",
]


class ColorRangeWarning(MaterialRangeWarning):
    """A material table does not cover the visible range."""


class ColorResult(NamedTuple):
    """Colour coordinates on a last axis of length 3. ``luminous`` is ``Y / 100``."""

    XYZ: Array
    xyY: Array
    Lab: Array
    LCh: Array
    luminous: Array
    rgb: Array | None = None
    in_gamut: Array | None = None


def spectrum_to_color(R, weights: ColorimetricWeights, *, rgb_space=None, gamut="desaturate", adaptation="bradford") -> ColorResult:
    """Colour of a reflectance or transmittance ``(..., n_wl)``. Pure; pass ``rgb_space="sRGB"`` for screen colours."""
    XYZ = spectrum_to_XYZ(R, weights)
    white = weights.white_XYZ
    Lab = XYZ_to_Lab(XYZ, white)
    rgb = inside = None
    if rgb_space is not None:
        out = XYZ_to_RGB(XYZ, space=rgb_space, gamut=gamut, adaptation=adaptation, source_white_XYZ=white)
        rgb, inside = out.rgb, out.in_gamut
    fallback = white[:2] / jnp.sum(white)
    return ColorResult(XYZ, XYZ_to_xyY(XYZ, fallback_xy=fallback), Lab, Lab_to_LCh(Lab), XYZ[..., 1] / 100, rgb, inside)


@partial(jax.jit, static_argnames=("side", "mode", "polarization", "rgb_space", "gamut", "adaptation"))
def color_of(
    stack: Stack,
    weights: ColorimetricWeights,
    *,
    side="front",
    mode="R",
    angle=0.0,
    polarization="u",
    rgb_space=None,
    gamut="desaturate",
    adaptation="bradford",
) -> ColorResult | PolPair:
    """Colour of a stack in reflection (``mode="R"``) or transmission (``"T"``). Pure.

    ``angle`` in radians: a number gives fields ``(3,)``, an array ``(n_angles, 3)``. ``side="back"`` looks from the exit side; the angle is then in
    the exit medium. ``polarization="both"`` returns a ``PolPair`` of colours.
    """
    if side not in ("front", "back"):
        raise ValueError(f"side must be 'front' or 'back', got {side!r}")
    if mode not in ("R", "T"):
        raise ValueError(f"mode must be 'R' or 'T', got {mode!r}")
    stack = reverse_stack(stack) if side == "back" else stack
    out = spectrum(stack, weights.wavelengths, angle, polarization=polarization)

    def convert(s):
        values = getattr(s, mode)
        values = values[0] if jnp.ndim(angle) == 0 else values
        return spectrum_to_color(values, weights, rgb_space=rgb_space, gamut=gamut, adaptation=adaptation)

    return PolPair(convert(out.s), convert(out.p)) if polarization == "both" else convert(out)


def color_setup(
    wavelengths=None,
    *,
    illuminant="D65",
    observer="CIE1931_2",
    extrapolation="hold",
    wavelength_range=(380e-9, 780e-9),
    step=5e-9,
    dtype=None,
) -> ColorimetricWeights:
    """Weights on a uniform grid (host side). Use a smaller ``step`` for films thicker than about 1 um."""
    if wavelengths is None:
        wavelengths = uniform_grid(*wavelength_range, step)
    return make_colorimetric_weights(
        np.asarray(wavelengths, float), extrapolation=extrapolation, observer=observer, illuminant=illuminant, dtype=dtype
    )


def check_color_range(stack: Stack, weights: ColorimetricWeights) -> list[str]:
    """Messages about materials whose table does not cover the grid of ``weights`` (host side)."""
    return range_messages(stack, weights.wavelengths)


def color_report(stack: Stack, *, illuminant="D65", observer="CIE1931_2", wavelengths=None, **color_kw) -> ColorResult | PolPair:
    """:func:`color_of` in one call, with a range check (host side)."""
    weights = color_setup(wavelengths, illuminant=illuminant, observer=observer)
    for message in check_color_range(stack, weights):
        warnings.warn(message, ColorRangeWarning, stacklevel=2)
    return color_of(stack, weights, **color_kw)

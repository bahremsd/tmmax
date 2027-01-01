"""Colour appearance (CIECAM16) and differences between observers."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from ...color._safe import hue_deg, hypot, safe_div, safe_sqrt
from ...color.difference import delta_E2000
from ...color.spaces import XYZ_to_Lab
from ...color.weights import make_colorimetric_weights, spectrum_to_XYZ

__all__ = ["CAM16Spec", "CAM16_to_UCS", "XYZ_to_CAM16", "delta_E_CAM16UCS", "observer_metamerism"]

_M16 = np.array([[0.401288, 0.650173, -0.051461], [-0.250268, 1.204414, 0.045854], [-0.002079, 0.048952, 0.953127]])
_SURROUND = {"average": (0.69, 1.0, 1.0), "dim": (0.59, 0.9, 0.9), "dark": (0.525, 0.8, 0.8)}


class CAM16Spec(NamedTuple):
    """Lightness, chroma, hue (degrees), brightness, colourfulness, saturation."""

    J: Array
    C: Array
    h: Array
    Q: Array
    M: Array
    s: Array


def _power(x, p):
    """``|x|^p`` with a gradient of 0 at 0."""
    x = jnp.abs(x)
    ok = x > 0
    return jnp.where(ok, jnp.where(ok, x, 1) ** p, 0)


def XYZ_to_CAM16(XYZ, white_XYZ, *, L_A=64.0, Y_b=20.0, surround="average") -> CAM16Spec:
    """CIECAM16 appearance of XYZ (0 to 100). Pure.

    ``L_A``: luminance of the adapting field in cd/m^2 (about 20 % of the white). ``Y_b``: background. ``surround``: ``"average"``, ``"dim"``, ``"dark"`` or
    ``(c, N_c, F)``. C. Li et al., Color Res. Appl. 42, 703 (2017).
    """
    if isinstance(surround, str):
        if surround not in _SURROUND:
            raise ValueError(f"surround must be one of {list(_SURROUND)}, got {surround!r}")
        surround = _SURROUND[surround]
    c, N_c, F = surround
    white = jnp.asarray(white_XYZ)
    scale = 100 / white[1]  # relative luminance: only ratios to the white matter
    white, XYZ = white * scale, jnp.asarray(XYZ) * scale
    D = jnp.clip(F * (1 - jnp.exp((-jnp.asarray(L_A) - 42) / 92) / 3.6), 0, 1)
    k = 1 / (5 * jnp.asarray(L_A) + 1)
    F_L = 0.2 * k**4 * (5 * L_A) + 0.1 * (1 - k**4) ** 2 * jnp.cbrt(5 * jnp.asarray(L_A))
    n = Y_b / 100
    N = 0.725 * (1 / n) ** 0.2
    z = 1.48 + jnp.sqrt(n)
    gain = D * 100 / (_M16 @ white) + 1 - D

    def compress(rgb):
        x = _power(F_L * rgb / 100, 0.42)
        return jnp.sign(rgb) * 400 * x / (x + 27.13) + 0.1

    def achromatic(r):
        return (2 * r[..., 0] + r[..., 1] + r[..., 2] / 20 - 0.305) * N

    r = compress((XYZ @ _M16.T) * gain)
    A, A_w = achromatic(r), achromatic(compress((_M16 @ white) * gain))
    a = r[..., 0] - 12 * r[..., 1] / 11 + r[..., 2] / 11
    b = (r[..., 0] + r[..., 1] - 2 * r[..., 2]) / 9
    h = hue_deg(a, b)
    e = 0.25 * (jnp.cos(h * np.pi / 180 + 2) + 3.8)
    J = 100 * _power(jnp.maximum(A, 0) / A_w, c * z)
    Q = 4 / c * safe_sqrt(J / 100) * (A_w + 4) * F_L**0.25
    t = 50000 / 13 * N_c * N * e * hypot(a, b) / (r[..., 0] + r[..., 1] + 1.05 * r[..., 2])
    C = _power(t, 0.9) * safe_sqrt(J / 100) * (1.64 - 0.29**n) ** 0.73
    M = C * F_L**0.25
    return CAM16Spec(J, C, h, Q, M, 100 * safe_sqrt(safe_div(M, Q)))


def CAM16_to_UCS(spec: CAM16Spec) -> Array:
    """Uniform coordinates ``J', a', b'``."""
    J = 1.7 * spec.J / (1 + 0.007 * spec.J)
    M = jnp.log1p(0.0228 * spec.M) / 0.0228
    h = spec.h * np.pi / 180
    return jnp.stack([J, M * jnp.cos(h), M * jnp.sin(h)], -1)


def delta_E_CAM16UCS(XYZ1, XYZ2, white_XYZ, *, L_A=64.0, Y_b=20.0, surround="average") -> Array:
    """Distance in CAM16-UCS. Pure."""
    kw = {"L_A": L_A, "Y_b": Y_b, "surround": surround}
    a, b = (CAM16_to_UCS(XYZ_to_CAM16(x, white_XYZ, **kw)) for x in (XYZ1, XYZ2))
    return safe_sqrt(jnp.sum((a - b) ** 2, -1))


def observer_metamerism(spectra_a, spectra_b, wavelengths, *, observers=("CIE1931_2", "CIE2015_2"), illuminant="D65", extrapolation="hold") -> Array:
    """CIEDE2000 between two spectra for every observer, on a first axis (host side builds the weights)."""
    out = []
    for observer in observers:
        w = make_colorimetric_weights(wavelengths, extrapolation=extrapolation, observer=observer, illuminant=illuminant)
        out.append(delta_E2000(*(XYZ_to_Lab(spectrum_to_XYZ(x, w), w.white_XYZ) for x in (spectra_a, spectra_b))))
    return jnp.stack(out)

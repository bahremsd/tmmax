"""Numbers that describe one colour or a pair of colours."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...color.difference import metric_fn
from ...color.spaces import XYZ_to_Lab, XYZ_to_xyY
from ...color.weights import make_colorimetric_weights, spectrum_to_XYZ
from ...io.color_tables import load_observer

__all__ = [
    "Dominant",
    "Locus",
    "PlanckLocus",
    "cct_duv",
    "dominant_wavelength",
    "metamerism_index",
    "planckian_locus",
    "spectral_locus",
    "whiteness_cie",
    "xy_to_uv60",
    "yellowness_astm_e313",
]


class Locus(NamedTuple):
    """Chromaticity of pure light."""

    wavelength: Array  # (K,)
    xy: Array  # (K, 2)


class Dominant(NamedTuple):
    """``complementary`` is True for purples: ``wavelength`` is then on the opposite side of the white point."""

    wavelength: Array
    purity_excitation: Array
    purity_colorimetric: Array
    complementary: Array
    valid: Array


class PlanckLocus(NamedTuple):
    """CIE 1960 ``u, v`` of black bodies."""

    temperature: Array  # (M,)
    uv: Array  # (M, 2)


def spectral_locus(observer="CIE1931_2", *, band=(380e-9, 700e-9)) -> Locus:
    """The horseshoe of the chromaticity diagram (host side)."""
    t = load_observer(observer)
    keep = (t.wavelength >= band[0] - 1e-12) & (t.wavelength <= band[1] + 1e-12)
    xyz = t.values[keep]
    return Locus(jnp.asarray(t.wavelength[keep], float), jnp.asarray(xyz[:, :2] / xyz.sum(1, keepdims=True), float))


def _ray_hits(start, direction, a, b):
    """Distance along the ray to each segment ``a -> b``, ``inf`` where they do not meet; and the position on the segment."""
    edge, gap = b - a, a - start
    det = direction[0] * edge[:, 1] - direction[1] * edge[:, 0]
    ok = jnp.abs(det) > 1e-14
    det = jnp.where(ok, det, 1)
    t = (gap[:, 0] * edge[:, 1] - gap[:, 1] * edge[:, 0]) / det
    u = (gap[:, 0] * direction[1] - gap[:, 1] * direction[0]) / det
    good = ok & (t > 0) & (u >= -1e-9) & (u <= 1 + 1e-9)
    return jnp.where(good, t, jnp.inf), u


def dominant_wavelength(xy, white_xy, locus: Locus) -> Dominant:
    """Dominant wavelength and purity of chromaticities ``(..., 2)``. For reports; it has jumps and no useful gradient."""
    white = jnp.asarray(white_xy)

    def one(s):
        d = s - white
        size = jnp.linalg.norm(d)
        valid = size > 1e-6
        d = jnp.where(valid, d, jnp.asarray([1.0, 0.0], d.dtype))
        a, b = locus.xy[:-1], locus.xy[1:]
        ahead, u = _ray_hits(white, d, a, b)
        behind, u_back = _ray_hits(white, -d, a, b)
        purple, _ = _ray_hits(white, d, locus.xy[-1:], locus.xy[:1])
        i, j = jnp.argmin(ahead), jnp.argmin(behind)
        is_purple = ~jnp.isfinite(ahead[i])
        k, frac = jnp.where(is_purple, j, i), jnp.where(is_purple, u_back[j], u[i])
        wl = locus.wavelength[k] + frac * (locus.wavelength[k + 1] - locus.wavelength[k])
        edge = jnp.where(is_purple, purple[0], ahead[i])  # in units of |s - w|
        hit = white + edge * d
        pe = 1 / edge
        pc = pe * hit[1] / s[1]
        return Dominant(wl, jnp.where(valid, pe, 0), jnp.where(valid, pc, 0), is_purple & valid, valid & jnp.isfinite(edge))

    xy = jnp.asarray(xy)
    out = jax.vmap(one)(xy.reshape(-1, 2))
    return jax.tree_util.tree_map(lambda x: x.reshape(xy.shape[:-1]), out)


def xy_to_uv60(xy) -> Array:
    """CIE 1960 ``u, v``."""
    x, y = jnp.asarray(xy)[..., 0], jnp.asarray(xy)[..., 1]
    d = -2 * x + 12 * y + 3
    return jnp.stack([4 * x / d, 6 * y / d], -1)


def planckian_locus(*, t_min=1000.0, t_max=25000.0, n: int = 2000, observer="CIE1931_2", c2=1.4388e-2) -> PlanckLocus:
    """Black-body chromaticities on a logarithmic temperature scale (host side)."""
    t = np.geomspace(t_min, t_max, n)
    obs = load_observer(observer)
    um = obs.wavelength[None] * 1e6
    spd = um**-5 / np.expm1(c2 * 1e6 / (um * t[:, None]))
    XYZ = spd @ obs.values
    xy = XYZ[:, :2] / XYZ.sum(1, keepdims=True)
    return PlanckLocus(jnp.asarray(t, float), jnp.asarray(np.asarray(xy_to_uv60(xy), float), float))


def cct_duv(uv, locus: PlanckLocus) -> tuple[Array, Array]:
    """Correlated colour temperature in kelvin and signed distance from the black-body curve (positive above it). Pure."""

    def one(p):
        gap = p - locus.uv
        d2 = jnp.sum(gap**2, -1)
        i = jnp.clip(jnp.argmin(d2), 1, d2.shape[0] - 2)
        edge = locus.uv[i + 1] - locus.uv[i - 1]
        s = jnp.dot(p - locus.uv[i - 1], edge) / jnp.dot(edge, edge)  # foot on the chord
        curve = lambda s: (  # quadratic through the three nearest points  # noqa: E731
            locus.uv[i - 1] * (1 - s) * (1 - 2 * s) + locus.uv[i] * 4 * s * (1 - s) + locus.uv[i + 1] * s * (2 * s - 1)
        )
        for _ in range(3):  # Newton steps to the foot point on that curve
            slope = jax.jvp(curve, (s,), (jnp.ones_like(s),))[1]
            s = s + jnp.dot(p - curve(s), slope) / jnp.dot(slope, slope)
        log_t = jnp.log(locus.temperature[i - 1]) + s * jnp.log(locus.temperature[i + 1] / locus.temperature[i - 1])
        off = p - curve(s)
        return jnp.exp(log_t), jnp.sign(off[1]) * jnp.linalg.norm(off)

    uv = jnp.asarray(uv)
    t, duv = jax.vmap(one)(uv.reshape(-1, 2))
    return t.reshape(uv.shape[:-1]), duv.reshape(uv.shape[:-1])


def whiteness_cie(XYZ, white_XYZ, *, observer="CIE1931_2") -> tuple[Array, Array]:
    """CIE whiteness ``W`` and tint ``T`` for D65. Meaningful for ``40 < W < 5 Y - 280`` and ``-4 < T < 2``."""
    c, n = XYZ_to_xyY(XYZ), XYZ_to_xyY(white_XYZ)
    dx, dy = n[..., 0] - c[..., 0], n[..., 1] - c[..., 1]
    return c[..., 2] + 800 * dx + 1700 * dy, (1000 if observer != "CIE1964_10" else 900) * dx - 650 * dy


def yellowness_astm_e313(XYZ, *, coeffs=(1.2985, 1.1335)) -> Array:
    """ASTM E313 yellowness ``100 (Cx X - Cz Z) / Y``. The default coefficients are for D65 and the 2 degree observer."""
    XYZ = jnp.asarray(XYZ)
    return 100 * (coeffs[0] * XYZ[..., 0] - coeffs[1] * XYZ[..., 2]) / XYZ[..., 1]


def metamerism_index(
    R_a, R_b, wavelengths, *, ref="D65", test="A", observer="CIE1931_2", metric="dE2000", extrapolation="hold"
) -> tuple[Array, Array]:
    """Colour difference of two spectra under a reference and under a test light (host side builds the weights).

    A pair is metameric when the first number is close to 0 and the second is not. No correction for a remaining difference is applied.
    """
    out = []
    for light in (ref, test):
        w = make_colorimetric_weights(wavelengths, extrapolation=extrapolation, illuminant=light, observer=observer)
        Lab = [XYZ_to_Lab(spectrum_to_XYZ(R, w), w.white_XYZ) for R in (R_a, R_b)]
        out.append(metric_fn(metric)(*Lab))
    return tuple(out)

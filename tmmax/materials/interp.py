"""Interpolation in plain JAX: monotone cubic (PCHIP), natural cubic spline and the table evaluator.

``linear`` has zero second derivative inside every interval, so material GVD from a linear table is exactly 0. PCHIP has a
continuous first derivative and never overshoots; the cubic spline has a continuous second derivative (needed for GDD) and
can overshoot between points. All functions clamp outside the table: the caller decides about extrapolation.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from .. import units
from .types import MaterialMeta, Tabulated

__all__ = ["cubic_coeffs", "cubic_eval", "interpolate_table", "make_tabulated", "pchip", "pchip_slopes"]


def pchip_slopes(xp: Array, fp: Array) -> Array:
    """Fritsch-Carlson slopes of the monotone cubic through ``(xp, fp)`` with the usual three-point end rule."""
    h = jnp.diff(xp)
    s = jnp.diff(fp) / h
    if fp.shape[0] == 2:
        return jnp.array([s[0], s[0]])
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    same = s[1:] * s[:-1] > 0
    a, b = jnp.where(same, s[:-1], 1), jnp.where(same, s[1:], 1)
    inner = jnp.where(same, (w1 + w2) / (w1 / a + w2 / b), 0)

    def end(h0, h1, s0, s1):
        d = ((2 * h0 + h1) * s0 - h0 * s1) / (h0 + h1)
        d = jnp.where(jnp.sign(d) != jnp.sign(s0), 0, d)
        return jnp.where((jnp.sign(s0) != jnp.sign(s1)) & (jnp.abs(d) > 3 * jnp.abs(s0)), 3 * s0, d)

    first, last = end(h[0], h[1], s[0], s[1]), end(h[-1], h[-2], s[-1], s[-2])
    return jnp.concatenate([first[None], inner, last[None]])


def _cell(x, xp):
    x = jnp.clip(x, xp[0], xp[-1])
    i = jnp.clip(jnp.searchsorted(xp, x, side="right") - 1, 0, xp.shape[0] - 2)
    return x, i, xp[i + 1] - xp[i]


def pchip(x, xp: Array, fp: Array, slopes: Array | None = None) -> Array:
    """Evaluate the monotone cubic; constant outside the table."""
    slopes = pchip_slopes(xp, fp) if slopes is None else slopes
    x, i, h = _cell(x, xp)
    t = (x - xp[i]) / h
    m0, m1 = slopes[i] * h, slopes[i + 1] * h
    df = fp[i + 1] - fp[i]
    return fp[i] + t * (m0 + t * ((3 * df - 2 * m0 - m1) + t * (m0 + m1 - 2 * df)))


def cubic_coeffs(xp: Array, fp: Array) -> Array:
    """Second derivatives of the natural cubic spline at the knots."""
    n = xp.shape[0]
    if n == 2:
        return jnp.zeros_like(fp)
    h = jnp.diff(xp)
    s = jnp.diff(fp) / h
    zero, one = jnp.zeros(1, xp.dtype), jnp.ones(1, xp.dtype)
    lower = jnp.concatenate([zero, h[:-1], zero])
    diag = jnp.concatenate([one, 2 * (h[:-1] + h[1:]), one])
    upper = jnp.concatenate([zero, h[1:], zero])
    rhs = jnp.concatenate([zero, 6 * jnp.diff(s), zero]).astype(fp.dtype)
    scale = jnp.concatenate([one, 1 / diag[1:-1], one])  # metres squared would underflow in float32
    return jax.lax.linalg.tridiagonal_solve(lower * scale, diag * scale, upper * scale, (rhs * scale)[:, None])[:, 0]


def cubic_eval(xp: Array, fp: Array, coeffs: Array, x) -> Array:
    """Evaluate the natural cubic spline; constant outside the table."""
    x, i, h = _cell(x, xp)
    b = (x - xp[i]) / h
    a = 1 - b
    c0, c1 = coeffs[i] * h * h / 6, coeffs[i + 1] * h * h / 6
    return a * fp[i] + b * fp[i + 1] + a * (a * a - 1) * c0 + b * (b * b - 1) * c1


def _axis(wl, space):
    """Micrometres or eV, ascending with the table, so that curvatures stay in the float32 range."""
    if space == "wavelength":
        return wl / units.um
    if space == "energy":
        return -units.m_to_eV(wl)  # minus keeps the knots ascending
    raise ValueError(f"unknown space {space!r}; use 'wavelength' or 'energy'")


def _k_axis(k, m):
    return jnp.log(jnp.maximum(k, m.k_floor)) if m.log_k else k


def _coefficients(interp, xp, fp):
    if interp == "pchip":
        return pchip_slopes(xp, fp)
    if interp == "cubic":
        return cubic_coeffs(xp, fp)
    if interp == "linear":
        return jnp.zeros_like(fp)
    raise ValueError(f"unknown interp {interp!r}; use 'linear', 'pchip' or 'cubic'")


def make_tabulated(
    wavelength_m,
    n,
    k,
    *,
    interp: str = "pchip",
    space: str = "wavelength",
    log_k: bool = False,
    k_floor: float = 1e-12,
    extrapolation: str = "clamp",
    meta: MaterialMeta = MaterialMeta(),
) -> Tabulated:
    """A table with a chosen interpolation. Pure: use it inside a loss function to fit ``n`` and ``k`` at the knots.

    ``space="energy"`` interpolates against photon energy; ``log_k=True`` interpolates ``log(max(k, k_floor))``.
    """
    wl, n, k = map(jnp.asarray, (wavelength_m, n, k))
    base = Tabulated(wl, n, k, interp, extrapolation, meta, space=space, log_k=log_k, k_floor=k_floor)
    xp = _axis(wl, space)
    return Tabulated(
        wl,
        n,
        k,
        interp,
        extrapolation,
        meta,
        space=space,
        log_k=log_k,
        k_floor=k_floor,
        n_coef=_coefficients(interp, xp, n),
        k_coef=_coefficients(interp, xp, _k_axis(k, base)),
    )


def interpolate_table(m: Tabulated, wl) -> Array:
    """``nk`` of a ``Tabulated`` material for every setting other than plain linear clamping."""
    xp = _axis(m.wavelength_m, m.space)
    x = _axis(wl, m.space)
    kp = _k_axis(m.k, m)
    n_coef = _coefficients(m.interp, xp, m.n) if m.n_coef is None else m.n_coef
    k_coef = _coefficients(m.interp, xp, kp) if m.k_coef is None else m.k_coef

    def curve(fp, coef):
        if m.interp == "linear":
            value = jnp.interp(x, xp, fp)
            ends = (fp[1] - fp[0]) / (xp[1] - xp[0]), (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
        elif m.interp == "pchip":
            value, ends = pchip(x, xp, fp, coef), (coef[0], coef[-1])
        else:
            value = cubic_eval(xp, fp, coef, x)
            h0, h1 = xp[1] - xp[0], xp[-1] - xp[-2]
            ends = (fp[1] - fp[0]) / h0 - h0 * coef[1] / 6, (fp[-1] - fp[-2]) / h1 + h1 * coef[-2] / 6
        if m.extrapolation == "linear":
            below, above = jnp.minimum(x - xp[0], 0), jnp.maximum(x - xp[-1], 0)
            value = value + ends[0] * below + ends[1] * above
        elif m.extrapolation == "nan":
            value = jnp.where((x < xp[0]) | (x > xp[-1]), jnp.nan, value)
        elif m.extrapolation != "clamp":
            raise ValueError(f"unknown extrapolation {m.extrapolation!r}; use 'clamp', 'linear' or 'nan'")
        return value

    n, k = curve(m.n, n_coef), curve(kp, k_coef)
    if m.log_k:
        k = jnp.where(k > jnp.log(m.k_floor) + 1e-3, jnp.exp(k), 0) if m.interp == "linear" else jnp.exp(k)
    return jnp.add(n, jnp.multiply(1j, k))

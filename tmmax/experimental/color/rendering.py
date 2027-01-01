"""Colour rendering index of light behind a filter or a window (CIE 13.3)."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...color.illuminants import daylight_spd, planck_illuminant
from ...color.weights import extended_weights
from ...io.color_tables import load_daylight_basis, load_illuminant, load_observer, load_test_colours
from .descriptors import PlanckLocus, cct_duv, planckian_locus, xy_to_uv60

__all__ = ["RenderingResult", "RenderingTables", "colour_rendering_index", "rendering_setup"]


class RenderingTables(NamedTuple):
    """Everything on one wavelength grid."""

    wavelengths: Array  # (n,)
    light: Array  # (n,) illuminant
    cmf: Array  # (n, 3) integration weights of the observer
    samples: Array  # (n, 14) reflectance of the test colours
    locus: PlanckLocus
    daylight: tuple  # basis functions on the grid


class RenderingResult(NamedTuple):
    """``Ra`` is the mean of the first eight ``Ri``."""

    Ra: Array
    Ri: Array  # (..., 14)
    Ei: Array
    cct: Array


def rendering_setup(wavelengths, *, illuminant="D65", observer="CIE1931_2") -> RenderingTables:
    """Tables for a grid that covers 380 to 780 nm (host side); 5 nm steps are the standard."""
    wl = np.asarray(wavelengths, float)
    if wl[0] > 380e-9 * (1 + 1e-6) or wl[-1] < 780e-9 * (1 - 1e-6):
        raise ValueError("the wavelength grid must cover 380 to 780 nm")
    obs, light, tcs, day = load_observer(observer), illuminant, load_test_colours(), load_daylight_basis()
    light = load_illuminant(light) if isinstance(light, str) else light
    dtype = jnp.result_type(float)
    put = lambda x: jnp.asarray(x, dtype)  # noqa: E731
    column = lambda t, v: np.stack([np.interp(wl, t, c) for c in v.T], 1)  # noqa: E731
    return RenderingTables(
        put(wl),
        put(np.interp(wl, light.wavelength, light.values)),
        put(extended_weights(wl, obs.wavelength, obs.values, "hold") * 1e9),
        put(column(tcs.wavelength, tcs.values)),
        planckian_locus(observer=observer),
        (put(wl), put(column(day.wavelength, day.values))),
    )


def _uvY(XYZ):
    xy = XYZ[..., :2] / jnp.sum(XYZ, -1, keepdims=True)
    return xy_to_uv60(xy), XYZ[..., 1]


def _cd(uv):
    u, v = uv[..., 0], uv[..., 1]
    return (4 - u - 10 * v) / v, (1.708 * v + 0.404 - 1.481 * u) / v


def colour_rendering_index(T, tables: RenderingTables, *, reference: str = "illuminant") -> RenderingResult:
    """Colour rendering of the light ``T (..., n) * illuminant``. Pure and differentiable.

    ``reference="illuminant"`` compares with the unfiltered light, the practice for glazing. ``"cct"`` follows CIE 13.3: a black body below 5000 K
    and CIE daylight above, at the colour temperature of the filtered light.
    """
    if reference not in ("illuminant", "cct"):
        raise ValueError(f"reference must be 'illuminant' or 'cct', got {reference!r}")
    T = jnp.asarray(T)

    def one(t):
        test = t * tables.light
        uv_t, Y_t = _uvY(test @ tables.cmf)
        cct, _ = cct_duv(uv_t, tables.locus)
        if reference == "illuminant":
            ref = tables.light
        else:
            planck = planck_illuminant(tables.wavelengths, cct, c2=1.4388e-2)
            ref = jnp.where(cct < 5000, planck, daylight_spd(jnp.clip(cct, 4000, 25000), tables.wavelengths, tables.daylight))
        uv_r, Y_r = _uvY(ref @ tables.cmf)
        both = []
        for source, Y in ((test, Y_t), (ref, Y_r)):
            uv, Yi = _uvY((source * tables.samples.T) @ tables.cmf)
            both.append((uv, 100 * Yi / Y))
        (uv_ti, Y_ti), (uv_ri, Y_ri) = both
        (ct, dt), (cr, dr), (cti, dti) = _cd(uv_t), _cd(uv_r), _cd(uv_ti)
        c, d = cr / ct * cti, dr / dt * dti
        total = 16.518 + 1.481 * c - d
        moved = jnp.stack([(10.872 + 0.404 * c - 4 * d) / total, 5.520 / total], -1)

        def star(uv, Y):
            W = 25 * jnp.cbrt(Y) - 17
            return jnp.concatenate([13 * W[:, None] * (uv - uv_r), W[:, None]], -1)

        diff = star(uv_ri, Y_ri) - star(moved, Y_ti)
        E2 = jnp.sum(diff**2, -1)
        E = jnp.where(E2 > 0, jnp.sqrt(jnp.where(E2 > 0, E2, 1)), 0)
        R = 100 - 4.6 * E
        return RenderingResult(jnp.mean(R[:8]), R, E, cct)

    out = jax.vmap(one)(T.reshape(-1, T.shape[-1]))
    return jax.tree_util.tree_map(lambda x: x.reshape(*T.shape[:-1], *x.shape[1:]), out)

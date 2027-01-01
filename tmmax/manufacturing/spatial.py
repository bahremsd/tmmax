"""Optical response of every place on a part whose layers are not equally thick everywhere."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..api import Stack, spectrum
from ..batch import map_stacks

__all__ = ["UniformityStats", "area_yield", "clear_aperture_radius", "feature_wavelength_map", "spatial_map", "uniformity_metrics"]


def spatial_map(stack: Stack, thickness_maps, wavelengths, angles=None, *, polarization="s", chunk_size: int | None = 256, reducer=None) -> Any:
    """Spectrum of every pixel of ``thickness_maps (N, ny, nx)``: leaves ``(ny, nx, n_angles, n_wl)``.

    ``reducer(spectrum)`` keeps only what is needed per pixel (a colour, a merit) and saves memory.
    """
    maps = jnp.asarray(thickness_maps)
    n, ny, nx = maps.shape
    pixels = stack.with_thickness(jnp.moveaxis(maps.reshape(n, ny * nx), 0, -1))

    def solve(s, wl, th):
        out = spectrum(s, wl, th, polarization=polarization)
        return out if reducer is None else reducer(out)

    theta = jnp.zeros(1) if angles is None else jnp.atleast_1d(jnp.asarray(angles))
    out = map_stacks(solve, pixels, jnp.asarray(wavelengths), theta, chunk_size=chunk_size)
    return jax.tree_util.tree_map(lambda x: x.reshape(ny, nx, *x.shape[1:]), out)


def _crossing(x, y, level, rising):
    """First upward (or last downward) crossing of ``level`` by linear interpolation, NaN when there is none."""
    a, b = y[:-1] - level, y[1:] - level
    hit = (a < 0) & (b >= 0) if rising else (a >= 0) & (b < 0)
    i = jnp.argmax(hit) if rising else hit.size - 1 - jnp.argmax(hit[::-1])
    gap = jnp.where(hit[i], a[i] - b[i], 1.0)
    return jnp.where(hit.any(), x[i] + a[i] / gap * (x[i + 1] - x[i]), jnp.nan)


def _feature(y, x, feature, edge, level, relative):
    top = jnp.argmax(y)
    if feature == "edge":
        base = y.min() if relative else 0.0
        return _crossing(x, y, base + level * (y[top] - base) if relative else level, edge == "rising")
    if feature == "valley":
        return _feature(-y, x, "peak", edge, level, relative)
    i = jnp.clip(top, 1, y.size - 2)  # parabola through the three points around the largest value
    x0, x1, x2 = x[i - 1], x[i], x[i + 1]
    s01, s12 = (y[i] - y[i - 1]) / (x1 - x0), (y[i + 1] - y[i]) / (x2 - x1)
    curvature = (s12 - s01) / (x2 - x0)
    vertex = (x0 + x1) / 2 - s01 / (2 * jnp.where(curvature < 0, curvature, -1.0))
    inside = (top > 0) & (top < y.size - 1) & (curvature < 0)
    return jnp.where(inside, jnp.clip(vertex, x0, x2), jnp.nan)


def feature_wavelength_map(curve, wavelengths, *, feature="peak", edge="rising", level=0.5, relative=False) -> Array:
    """Wavelength of a spectral feature of ``curve (..., n_wl)``; NaN where it is not inside the grid.

    ``feature`` is ``"peak"``, ``"valley"`` or ``"edge"``. An edge is where the curve crosses ``level`` (``relative``: a fraction of the way from its
    minimum to its maximum).
    """
    if feature not in ("peak", "valley", "edge") or edge not in ("rising", "falling"):
        raise ValueError("feature must be 'peak', 'valley' or 'edge' and edge 'rising' or 'falling'")
    y, x = jnp.asarray(curve), jnp.asarray(wavelengths)
    return jax.vmap(lambda row: _feature(row, x, feature, edge, level, relative))(y.reshape(-1, y.shape[-1])).reshape(y.shape[:-1])


class UniformityStats(NamedTuple):
    """Extremes, mean, rms and the usual "+- percent" number of a map."""

    minimum: Array
    maximum: Array
    mean: Array
    rms: Array  # standard deviation over the area
    pm_percent: Array  # half the spread over the mean, the usual "+- x %"


def uniformity_metrics(rel_map, pixel_mask=None) -> UniformityStats:
    """Spread of a map ``(..., ny, nx)`` over the area where ``pixel_mask`` is true."""
    x = jnp.asarray(rel_map)
    use = jnp.ones(x.shape[-2:], bool) if pixel_mask is None else jnp.asarray(pixel_mask, bool)
    axes = (-2, -1)
    low, high = jnp.min(x, axes, where=use, initial=jnp.inf), jnp.max(x, axes, where=use, initial=-jnp.inf)
    mean = jnp.mean(x, axes, where=use)
    return UniformityStats(low, high, mean, jnp.std(x, axes, where=use), 50 * (high - low) / mean)


def area_yield(passed, *, pixel_mask=None) -> Array:
    """Fraction of the area ``(..., ny, nx)`` that is good."""
    return jnp.mean(jnp.asarray(passed, float), (-2, -1), where=None if pixel_mask is None else jnp.asarray(pixel_mask, bool))


def clear_aperture_radius(passed, xy_grid, center=(0.0, 0.0)) -> Array:
    """Radius in metres of the largest circle around ``center`` without a failing pixel (its distance to the nearest one)."""
    xy = jnp.asarray(xy_grid)
    r = jnp.sqrt(jnp.sum((xy - jnp.asarray(center, xy.dtype)) ** 2, -1))
    return jnp.min(jnp.where(jnp.asarray(passed, bool), jnp.inf, r), (-2, -1))

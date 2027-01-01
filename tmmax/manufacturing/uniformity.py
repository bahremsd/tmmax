"""Where the material lands: thickness maps of static, planetary and dome holders.

A source at ``s`` with axis ``a`` emits like ``cos^n``. A surface point ``p`` with the normal ``m`` receives
``cos^n(angle at the source) cos(angle at the part) / |p - s|^2``. Coordinates: ``z = 0`` is the plane of the source, the part sits above it and looks
down. Lengths are metres and angles radians.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = [
    "Dome",
    "Mask",
    "Planetary",
    "PointSource",
    "StaticHolder",
    "check_time_resolution",
    "flux",
    "layer_thickness_maps",
    "material_maps",
    "part_grid",
    "relative_thickness_map",
]


class PointSource(NamedTuple):
    """Evaporation source; ``exponent`` 1 is a small flat source (Knudsen), 0 a point that emits evenly."""

    position: Any = (0.0, 0.0, 0.0)
    axis: Any = (0.0, 0.0, 1.0)
    exponent: Any = 1.0


class Mask(NamedTuple):
    """Convex blocker with the outline ``polygon (M, 2)`` in counter-clockwise order at the height ``z``."""

    polygon: Any
    z: Any


def _holder(data, meta):
    def wrap(cls):
        cls = dataclass(frozen=True, eq=False)(cls)
        return jax.tree_util.register_dataclass(cls, data_fields=data, meta_fields=meta)

    return wrap


def _turn(angle):
    c, s, zero, one = jnp.cos(angle), jnp.sin(angle), jnp.zeros_like(angle), jnp.ones_like(angle)
    return jnp.stack([jnp.stack([c, -s, zero], -1), jnp.stack([s, c, zero], -1), jnp.stack([zero, zero, one], -1)], -2)


@_holder(["height"], ["spin", "n_time"])
class StaticHolder:
    """Flat part at ``height`` above the source plane, centred on the axis; ``spin`` turns it about its centre."""

    height: Any
    spin: bool = True
    n_time: int = 256

    def poses(self, xy):
        times = jnp.arange(self.n_time if self.spin else 1) / self.n_time
        local = jnp.concatenate([xy, jnp.broadcast_to(jnp.asarray(self.height, xy.dtype), (*xy.shape[:-1], 1))], -1)
        p = jnp.einsum("tij,...j->t...i", _turn(2 * jnp.pi * times.astype(xy.dtype)), local)
        return p, jnp.broadcast_to(jnp.asarray([0.0, 0.0, -1.0], xy.dtype), p.shape)


@_holder(["main_radius", "height", "tilt", "gear_ratio"], ["n_time", "n_rev"])
class Planetary:
    """The part circles at ``main_radius`` and spins ``gear_ratio`` times per main turn relative to its arm; ``tilt`` leans it towards the axis.

    ``n_rev`` main turns are averaged: choose it so that ``n_rev * gear_ratio`` is close to a whole number.
    """

    main_radius: Any
    height: Any
    tilt: Any = 0.0
    gear_ratio: Any = 2.3
    n_time: int = 2048
    n_rev: int = 1

    def poses(self, xy):
        turn = (2 * jnp.pi * self.n_rev * (jnp.arange(self.n_time) + 0.5) / self.n_time).astype(xy.dtype)
        spin, orbit = _turn(turn * self.gear_ratio), _turn(turn)
        c, s = jnp.cos(jnp.asarray(self.tilt, xy.dtype)), jnp.sin(jnp.asarray(self.tilt, xy.dtype))
        lean = jnp.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])  # the lower face turns towards the axis for tilt > 0
        flat = jnp.concatenate([xy, jnp.zeros((*xy.shape[:-1], 1), xy.dtype)], -1)
        arm = jnp.stack([jnp.asarray(v, xy.dtype) for v in (self.main_radius, 0.0, self.height)])
        body = jnp.einsum("ij,tjk,...k->t...i", lean, spin, flat) + arm
        p = jnp.einsum("tij,t...j->t...i", orbit, body)
        normal = jnp.einsum("tij,j->ti", orbit, lean @ jnp.asarray([0.0, 0.0, -1.0], xy.dtype))
        return p, jnp.broadcast_to(normal.reshape(self.n_time, *(1,) * (xy.ndim - 1), 3), p.shape)


@_holder(["radius", "center_height"], ["spin", "n_time"])
class Dome:
    """Concave sphere of ``radius`` around ``(0, 0, center_height)`` facing the source; the part coordinates are its x and y."""

    radius: Any
    center_height: Any
    spin: bool = True
    n_time: int = 256

    def poses(self, xy):
        depth = jnp.sqrt(self.radius**2 - jnp.sum(xy**2, -1, keepdims=True))
        local = jnp.concatenate([xy, depth], -1)
        times = (jnp.arange(self.n_time if self.spin else 1) / self.n_time).astype(xy.dtype)
        v = jnp.einsum("tij,...j->t...i", _turn(2 * jnp.pi * times), local)
        return v + jnp.asarray([0.0, 0.0, 1.0], xy.dtype) * self.center_height, -v / self.radius


def _blocked(p, s, mask):
    """True where the line from the source to the part crosses the convex polygon."""
    polygon = jnp.asarray(mask.polygon, p.dtype)
    u = (mask.z - s[2]) / (p[..., 2] - s[2])
    hit = s[:2] + u[..., None] * (p[..., :2] - s[:2])
    edge = jnp.roll(polygon, -1, 0) - polygon
    to = hit[..., None, :] - polygon
    left = edge[:, 0] * to[..., 1] - edge[:, 1] * to[..., 0]
    return jnp.all(left > 0, -1) & (u > 0) & (u < 1)


def flux(p, normal, source: PointSource, *, mask: Mask | None = None) -> Array:
    """Arrival rate ``(...,)`` at the points ``p (..., 3)`` with unit normals ``normal``. Pure."""
    p = jnp.asarray(p)
    s, axis = jnp.asarray(source.position, p.dtype), jnp.asarray(source.axis, p.dtype)
    ray = p - s
    r2 = jnp.sum(ray**2, -1)
    r = jnp.sqrt(r2)
    out, into = ray @ (axis / jnp.linalg.norm(axis)) / r, -jnp.sum(ray * normal, -1) / r
    lit = (out > 0) & (into > 0)
    if mask is not None:
        lit &= ~_blocked(p, s, mask)
    return jnp.where(lit, jnp.where(lit, out, 1.0) ** source.exponent * into / r2, 0)


def _arrival(holder, source, xy, mask):
    return jnp.mean(flux(*holder.poses(xy), source, mask=mask), 0)


@partial(jax.jit, static_argnames=("pixel_chunk",))
def _map(holder, source, xy, mask, reference, pixel_chunk):
    flat = xy.reshape(-1, 2)
    one = lambda q: _arrival(holder, source, q, mask)
    T = one(flat) if pixel_chunk is None else jax.lax.map(one, flat, batch_size=pixel_chunk)
    return (T / one(reference)).reshape(xy.shape[:-1])


def relative_thickness_map(holder, source: PointSource, xy_grid, *, mask=None, reference_xy=(0.0, 0.0), pixel_chunk: int | None = 1024) -> Array:
    """Thickness on ``xy_grid (ny, nx, 2)`` relative to the point ``reference_xy`` where the thickness is controlled. Pure and differentiable."""
    xy = jnp.asarray(xy_grid, jnp.result_type(float))
    return _map(holder, source, xy, mask, jnp.asarray(reference_xy, xy.dtype), pixel_chunk)


def part_grid(size, n: int, *, height=None) -> np.ndarray:
    """Pixel centres ``(ny, n, 2)`` of a rectangular part of the width ``size`` (and ``height``) in metres, centred on zero."""
    height = size if height is None else height
    ny = max(1, round(n * height / size))
    x, y = ((np.arange(m) + 0.5) / m - 0.5 for m in (n, ny))
    return np.stack(np.meshgrid(x * size, y * height), -1)


def material_maps(holder, sources, xy_grid, **kw) -> Array:
    """One map per source, ``(n_sources, ny, nx)``: every material has its own crucible."""
    return jnp.stack([relative_thickness_map(holder, s, xy_grid, **kw) for s in sources])


def layer_thickness_maps(layer_thickness, material_ids, maps_per_material) -> Array:
    """``(N, ny, nx)`` metres: the thickness of each layer at the reference point times the map of its material."""
    return jnp.asarray(layer_thickness)[:, None, None] * jnp.asarray(maps_per_material)[jnp.asarray(material_ids)]


def check_time_resolution(holder, source, xy_grid, **kw) -> float:
    """Largest change of the map when ``n_time`` doubles (host side)."""
    import dataclasses

    fine = dataclasses.replace(holder, n_time=2 * holder.n_time)
    a, b = (relative_thickness_map(h, source, xy_grid, **kw) for h in (holder, fine))
    return float(jnp.abs(a - b).max())

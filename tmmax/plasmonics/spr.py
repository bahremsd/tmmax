"""Surface plasmon resonance: position, width and sensitivity of the dip in ``R_p``.

The stack goes from the prism to the sample. The dip is a minimum of ``R(x)``, where ``x`` is the angle inside the prism (radians) or the wavelength
(metres). Everything is differentiable, also with respect to thicknesses and optical constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..api import Stack
from ..core import coherent_point
from ..materials import resolve_nk
from ..roots import bisect_scan, newton_scan, root_implicit

__all__ = [
    "Resonance",
    "SPRSensor",
    "figure_of_merit",
    "find_resonance",
    "intensity_sensitivity",
    "make_sensor",
    "phase_sensitivity",
    "reflectance",
    "resonance_metrics",
    "resonance_sensitivity",
    "spp_index",
    "spr_matching_angle",
]


def spp_index(n_metal, n_sample) -> Array:
    """Effective index of the plasmon between two half-spaces, ``sqrt(e1 e2 / (e1 + e2))``."""
    a, b = jnp.asarray(n_metal) ** 2, jnp.asarray(n_sample) ** 2
    return jnp.sqrt(a * b / (a + b) + 0j)


def spr_matching_angle(n_metal, n_sample, n_prism) -> Array:
    """Angle in the prism where the light matches the plasmon of a thick metal; the real dip lies a little lower for a thin film."""
    return jnp.arcsin(jnp.real(spp_index(n_metal, n_sample)) / n_prism)


@partial(jax.tree_util.register_dataclass, data_fields=["stack", "fixed"], meta_fields=["scan", "polarization"])
@dataclass(frozen=True, eq=False)
class SPRSensor:
    """A stack and the coordinate that is held constant: the wavelength for ``scan="angle"``, the angle for ``scan="wavelength"``."""

    stack: Stack
    fixed: Any
    scan: str = "angle"
    polarization: str = "p"


def make_sensor(stack: Stack, *, wavelength=None, angle=None, polarization: str = "p") -> SPRSensor:
    """Give the wavelength to scan the angle, or the angle inside the prism to scan the wavelength."""
    if (wavelength is None) == (angle is None):
        raise ValueError("give either wavelength= (angle scan) or angle= (wavelength scan)")
    scan = "angle" if angle is None else "wavelength"
    return SPRSensor(stack, jnp.asarray(wavelength if angle is None else angle, float), scan, polarization)


def _solve(x, dn, sensor):
    wl, theta = (sensor.fixed, x) if sensor.scan == "angle" else (x, sensor.fixed)
    n = resolve_nk(sensor.stack.materials, sensor.stack.layout, jnp.asarray(wl)[None])[0].at[-1].add(dn)
    n0 = jnp.real(n[0])
    return coherent_point(n, sensor.stack.thickness, wl, n0 * jnp.sin(theta), polarization=sensor.polarization)


def reflectance(x, sensor: SPRSensor, dn_sample=0.0) -> Array:
    """``R`` at the scan coordinates ``x (...)``; ``dn_sample`` shifts the index of the sample (the exit medium)."""
    x = jnp.asarray(x, jnp.result_type(float))
    return jax.vmap(lambda v: _solve(v, dn_sample, sensor).R)(x.ravel()).reshape(x.shape)


def _unit(sensor):
    return 1.0 if sensor.scan == "angle" else 1e-6  # radians or micrometres keep second derivatives in the range of float32


def _slope(u, p):
    dn, sensor = p
    s = _unit(sensor)
    return jax.grad(lambda v: _solve(v * s, dn, sensor).R)(u)


def find_resonance(x0, sensor: SPRSensor, dn_sample=0.0, *, n_iter: int = 20) -> Array:
    """The minimum next to ``x0``. Its gradient follows from the implicit function theorem."""
    s = _unit(sensor)
    solver = lambda f, x, p: newton_scan(f, x, p, n_iter=n_iter, max_step=0.02)
    start = jnp.asarray(x0, jnp.result_type(float)) / s
    return root_implicit(_slope, solver, start, (jnp.asarray(dn_sample, start.dtype), sensor)) * s


class Resonance(NamedTuple):
    """Position, minimum and width of a resonance."""

    x_res: Array
    R_min: Array
    fwhm: Array  # width where R is half-way between R_min and R_ref
    depth: Array  # R_ref - R_min
    R_ref: Array


def resonance_metrics(x0, sensor: SPRSensor, *, bracket, dn_sample=0.0, R_ref: str | float = "local_max", n_grid: int = 128) -> Resonance:
    """Depth and width of the dip next to ``x0`` inside ``bracket = (low, high)``.

    ``R_ref`` is the level without the dip: ``"local_max"`` (the largest value on the low side, as near the critical angle), ``"one"`` or a number. Papers
    differ here, so state it with the width. The width is NaN when a flank lies outside the bracket.
    """
    x = find_resonance(x0, sensor, dn_sample)
    f = lambda v: _solve(v, dn_sample, sensor).R
    low, high = (jnp.asarray(b, x.dtype) for b in bracket)
    left = low + (x - low) * jnp.linspace(0, 1, n_grid)
    values = jax.vmap(f)(left)
    ref = jnp.max(values) if R_ref == "local_max" else jnp.asarray(1.0 if R_ref == "one" else R_ref, x.dtype)
    bottom = f(x)
    level = (bottom + ref) / 2
    start = jax.lax.stop_gradient(left[jnp.argmax(values)] if R_ref == "local_max" else low)
    flank = lambda v, _: f(v) - level
    return Resonance(x, bottom, bisect_scan(flank, x, high, None) - bisect_scan(flank, start, x, None), ref - bottom, ref)


def resonance_sensitivity(x_res, sensor: SPRSensor, dn_sample=0.0) -> Array:
    """Shift of the dip per unit of sample index, ``-R_xn / R_xx``: rad per RIU or metres per RIU."""
    s, u = _unit(sensor), jnp.asarray(x_res, jnp.result_type(float)) / _unit(sensor)
    dn = jnp.asarray(dn_sample, u.dtype)
    return -jax.grad(lambda d: _slope(u, (d, sensor)))(dn) / jax.grad(lambda v: _slope(v, (dn, sensor)))(u) * s


def figure_of_merit(sensitivity, fwhm) -> Array:
    """Sensitivity over width, 1/RIU."""
    return sensitivity / fwhm


def intensity_sensitivity(x, sensor: SPRSensor, dn_sample=0.0) -> Array:
    """``dR/dn`` of the sample at a fixed working point ``x``."""
    return jax.grad(lambda d: _solve(x, d, sensor).R)(jnp.asarray(dn_sample, jnp.result_type(float)))


def phase_sensitivity(x, sensor: SPRSensor, dn_sample=0.0) -> Array:
    """Change of the phase of ``r`` in rad per RIU at a fixed working point."""
    dn = jnp.asarray(dn_sample, jnp.result_type(float))
    r, dr = jax.jvp(lambda d: _solve(x, d, sensor).r, (dn,), (jnp.ones_like(dn),))
    return jnp.imag(dr / r)

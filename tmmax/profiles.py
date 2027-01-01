"""Layers whose index changes with depth, cut into thin slices. The error falls with the square of the number of slices."""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .materials import Constant, Gridded, is_material, mixture
from .stack import Stack

__all__ = [
    "discretization_error",
    "discretize_index",
    "erf_profile",
    "exponential_profile",
    "graded_stack",
    "linear_profile",
    "mixture_layers",
    "richardson_extrapolate",
    "sinusoidal_profile",
    "slice_midpoints",
    "stack_from_nk",
    "sublayers_for_tolerance",
]


def slice_midpoints(length, n_sublayers: int) -> tuple[Array, Array]:
    """Centres and widths of ``n_sublayers`` equal slices of ``length``."""
    width = jnp.asarray(length, jnp.result_type(float)) / n_sublayers
    return (jnp.arange(n_sublayers) + 0.5) * width, jnp.full(n_sublayers, 1.0) * width


def linear_profile(z, n_start, n_end) -> Array:
    """Straight line for ``z`` from 0 to 1."""
    return n_start + (n_end - n_start) * jnp.asarray(z)


def exponential_profile(z, n_start, n_end) -> Array:
    """``n_start (n_end / n_start)^z``."""
    return n_start * (jnp.asarray(n_end) / n_start) ** jnp.asarray(z)


def sinusoidal_profile(z, n_avg, amplitude, n_periods, phase=0.0) -> Array:
    """``n_avg + amplitude sin(2 pi n_periods z + phase)``."""
    return n_avg + amplitude * jnp.sin(2 * np.pi * n_periods * jnp.asarray(z) + phase)


def erf_profile(z, n_start, n_end, *, centre=0.5, width=0.1) -> Array:
    """Interdiffusion: an error function with standard deviation ``width`` around ``centre``, both in units of the layer."""
    return n_start + (n_end - n_start) * 0.5 * (1 + jax.scipy.special.erf((jnp.asarray(z) - centre) / (np.sqrt(2) * width)))


def discretize_index(profile: Callable, thickness, n_sublayers: int, *args, **kw) -> tuple[Array, Array]:
    """``(n (K,), d (K,))`` for ``profile(z, *args)`` with ``z`` from 0 (top) to 1, evaluated in the middle of each slice. Pure."""
    z, _ = slice_midpoints(1.0, n_sublayers)
    return profile(z, *args, **kw), slice_midpoints(thickness, n_sublayers)[1]


def _constant(n):
    n = jnp.asarray(n)
    dtype = jnp.result_type(float)
    return Constant(jnp.real(n).astype(dtype), jnp.imag(n).astype(dtype))


def graded_stack(layers, thickness, *, incident=1.0, exit=1.0) -> Stack:
    """A stack of slices. ``layers`` holds ``K`` index values (traced values are fine) or ``K`` materials, for example from :func:`mixture_layers`. Pure."""
    materials = layers if isinstance(layers, (tuple, list)) else [jnp.asarray(layers)[k] for k in range(jnp.shape(layers)[0])]
    outer = [m if is_material(m) else _constant(m) for m in (incident, exit)]
    inner = [m if is_material(m) else _constant(m) for m in materials]
    n = len(inner)
    return Stack((outer[0], *inner, outer[1]), jnp.arange(n + 2, dtype=jnp.int32), jnp.asarray(thickness), ())


def stack_from_nk(columns, thickness, wavelengths, *, incident=1.0, exit=1.0) -> Stack:
    """A stack from index columns ``(n_wl, K)`` on a wavelength grid. Call :func:`tmmax.spectrum` with the same grid. Pure."""
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    z = jnp.asarray(columns)
    ok = jnp.ones(wl.shape, bool)
    slices = tuple(Gridded(wl, jnp.real(z[:, k]), jnp.imag(z[:, k]), ok) for k in range(z.shape[1]))
    return graded_stack(slices, thickness, incident=incident, exit=exit)


def mixture_layers(a, b, fraction, *, model="bruggeman", host: int = 0) -> tuple:
    """``K`` mixtures with a volume fraction ``fraction (K,)`` of ``b``."""
    f = jnp.asarray(fraction)
    return tuple(mixture((a, b), jnp.stack([1 - f[k], f[k]]), model=model, host=host) for k in range(f.shape[0]))


def richardson_extrapolate(value_k, value_2k, *, order: int = 2) -> tuple[Array, Array]:
    """A better value from ``K`` and ``2 K`` slices, and the size of the error that is left in the second one. Pure."""
    gain = 2**order - 1
    diff = value_2k - value_k
    return value_2k + diff / gain, jnp.abs(diff) / gain


def discretization_error(fn: Callable[[int], Array], n_sublayers: int, *, order: int = 2) -> tuple[Array, Array]:
    """``(value, error)`` of ``fn(K)`` from two runs, with ``K`` and ``2 K`` slices (host side)."""
    return richardson_extrapolate(fn(n_sublayers), fn(2 * n_sublayers), order=order)


def sublayers_for_tolerance(fn: Callable[[int], Array], tol: float, *, start: int = 8, max_sublayers: int = 1024) -> int:
    """Smallest tested number of slices whose error is below ``tol`` (host side)."""
    k, value = start, fn(start)
    while 2 * k <= max_sublayers:
        finer = fn(2 * k)
        _, error = richardson_extrapolate(value, finer)
        k, value = 2 * k, finer
        if float(jnp.max(error)) < tol:
            return k
    raise ValueError(f"the error is still above {tol:g} with {k} slices")

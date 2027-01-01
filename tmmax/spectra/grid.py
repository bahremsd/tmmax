"""Is the wavelength grid fine enough for the interference fringes of a stack?"""

from __future__ import annotations

import math
import warnings
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..core import normal_q

__all__ = [
    "GridReport",
    "SpectralGridWarning",
    "StepAdvice",
    "check_grid",
    "recommended_step",
    "steps_per_fringe",
    "uniform_grid",
]


class SpectralGridWarning(UserWarning):
    """The wavelength grid is too coarse for the fringes of a coherent layer."""


class GridReport(NamedTuple):
    """Result of :func:`check_grid` for the worst layer."""

    ok: bool
    worst_layer: int  # -1 when there is no coherent layer
    worst_wavelength: float
    steps_per_fringe: float
    messages: tuple[str, ...]


class StepAdvice(NamedTuple):
    """Result of :func:`recommended_step` (metres)."""

    step: float
    fringe_period: float
    limited_by_floor: bool


def _phase(nk, thickness, wavelengths, xi):
    """Round-trip phase of every layer ``(n_wl, N)``."""
    nk = jnp.asarray(nk)
    q = normal_q(nk, jnp.broadcast_to(jnp.asarray(xi), nk.shape[:1]))
    return 4 * jnp.pi * jnp.asarray(thickness) * jnp.real(q[:, 1:-1]) / jnp.asarray(wavelengths)[:, None]


def steps_per_fringe(nk, thickness, wavelengths, xi=0.0) -> Array:
    """Grid steps per interference fringe, ``(n_wl - 1, N)``. Pure. ``nk`` is ``(n_wl, N+2)``.

    Uses the real phase difference between neighbouring grid points, so dispersion (the group index) counts.
    """
    step = jnp.abs(jnp.diff(_phase(nk, thickness, wavelengths, xi), axis=0))
    return 2 * jnp.pi / jnp.maximum(step, jnp.finfo(step.dtype).tiny * 1e3)


def check_grid(nk, thickness, wavelengths, xi=0.0, *, incoherent=(), min_steps=4.0, warn=True) -> GridReport:
    """Edge check: warn when a coherent layer has fewer than ``min_steps`` grid steps per fringe."""
    wl = np.asarray(wavelengths)
    count = np.asarray(steps_per_fringe(nk, thickness, wavelengths, xi)).copy()
    if any(incoherent):
        count[:, np.asarray(incoherent, bool)] = np.inf
    if count.size == 0 or not np.isfinite(count).any():
        return GridReport(True, -1, float("nan"), math.inf, ())
    i, j = np.unravel_index(np.argmin(count), count.shape)
    worst = float(count[i, j])
    messages: tuple[str, ...] = ()
    if worst < min_steps:
        kind = "aliased" if worst < 2 else "undersampled"
        messages = (
            f"the wavelength grid is {kind}: layer {j} has {worst:.2g} grid steps per fringe near "
            f"{wl[i]:.4g} m (want >= {min_steps:g}). Refine the grid (see recommended_step), mark the layer "
            "as incoherent, or average over the instrument bandwidth",
        )
        if warn:
            warnings.warn(messages[0], SpectralGridWarning, stacklevel=2)
    return GridReport(not messages, int(j), float(wl[i]), worst, messages)


def recommended_step(nk_fn, thickness, wavelength_range, *, xi=0.0, samples_per_fringe=6.0, min_step=1e-9, incoherent=()) -> StepAdvice:
    """Wavelength step that resolves every coherent fringe with ``samples_per_fringe`` points.

    ``nk_fn(wavelengths) -> (n_wl, N+2)`` or a constant ``(N+2,)`` index. When the answer is below ``min_step``
    the floor wins and ``limited_by_floor`` is ``True``: treat the thick layer as incoherent instead.
    """
    lo, hi = wavelength_range
    d = np.where(np.asarray(incoherent, bool), 0, thickness) if any(incoherent) else np.asarray(thickness, float)
    n_probe = 512
    wl = np.linspace(lo, hi, n_probe)
    nk = nk_fn(jnp.asarray(wl)) if callable(nk_fn) else np.tile(np.asarray(nk_fn), (n_probe, 1))
    with np.errstate(divide="ignore"):
        q = np.sqrt(np.asarray(nk, complex) ** 2 - np.asarray(xi) ** 2)
        phase = 4 * np.pi * d * q.real[:, 1:-1] / wl[:, None]
        slope = np.abs(np.diff(phase, axis=0)) / (wl[1] - wl[0])
        period = 2 * np.pi / slope.max() if slope.size and slope.max() > 0 else math.inf
    step = period / samples_per_fringe
    return StepAdvice(float(max(step, min_step)), float(period), bool(step < min_step))


def uniform_grid(start: float, stop: float, step: float, *, dtype=None) -> Array:
    """``start, start + step, ...`` up to and including ``stop`` when it is aligned; built in float64."""
    n = int(math.floor((stop - start) / step + 1e-9)) + 1
    return jnp.asarray(start + step * np.arange(n), jnp.result_type(float) if dtype is None else dtype)

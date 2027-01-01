"""Specifications and yield: how many parts pass?"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..optim import smooth_min
from .monte_carlo import as_callable, monte_carlo

__all__ = [
    "ScalarLimit",
    "SpecObservable",
    "SpecWindow",
    "YieldResult",
    "check_spec",
    "smooth_yield",
    "spec_margins",
    "wilson_interval",
    "yield_estimate",
]


class SpecWindow(NamedTuple):
    """``lower <= quantity <= upper`` for all wavelengths in the window (metres) at one angle (radians)."""

    wl_min: float
    wl_max: float
    lower: float = 0.0
    upper: float = 1.0
    quantity: str = "T"
    angle: float = 0.0


class ScalarLimit(NamedTuple):
    """Limits on one entry of an observable that returns a dict or a NamedTuple."""

    key: str
    lower: float = -math.inf
    upper: float = math.inf


class YieldResult(NamedTuple):
    """Fraction of good parts and its confidence interval."""

    yield_: Array
    lo: Array
    hi: Array
    n: Array


def spec_margins(output, wavelengths, windows: Sequence, angles=None) -> Array:
    """Distance to the nearest limit for every checked value, ``(n_values,)``; negative means out of spec. Pure.

    Values outside the windows give ``+inf``.
    """
    parts = []
    for w in windows:
        if isinstance(w, ScalarLimit):
            x = jnp.ravel(output[w.key] if isinstance(output, dict) else getattr(output, w.key))
            parts.append(jnp.minimum(x - w.lower, w.upper - x))
            continue
        x = getattr(output, w.quantity)
        wl = jnp.asarray(wavelengths)
        th = jnp.zeros(1, wl.dtype) if angles is None else jnp.atleast_1d(jnp.asarray(angles))
        pad = 1e-6 * w.wl_max
        inside = (wl >= w.wl_min - pad) & (wl <= w.wl_max + pad)
        inside = inside & (jnp.abs(th - w.angle) <= 1e-6)[:, None]
        parts.append(jnp.where(inside, jnp.minimum(x - w.lower, w.upper - x), jnp.inf).ravel())
    return jnp.concatenate(parts)


@partial(jax.tree_util.register_dataclass, data_fields=["inner", "wavelengths", "angles"], meta_fields=["windows", "temperature"])
@dataclass(frozen=True, eq=False)
class SpecObservable:
    """1 for a good part and 0 for a bad one; with ``temperature`` a smooth step of that width in units of the quantity."""

    inner: Any
    wavelengths: Array
    angles: Array | None
    windows: tuple
    temperature: float | None = None

    def __call__(self, d):
        m = spec_margins(self.inner(d), self.wavelengths, self.windows, self.angles)
        if self.temperature is None:
            return (jnp.min(m) >= 0).astype(m.dtype)
        used = jnp.isfinite(m)
        worst = smooth_min(jnp.where(used, m, 0), 1 / self.temperature, where=used)
        return jax.nn.sigmoid(worst / self.temperature)


def wilson_interval(p, n, confidence: float = 0.95) -> tuple[Array, Array]:
    """Wilson score interval of a fraction ``p`` from ``n`` trials."""
    from scipy.stats import norm

    z = float(norm.ppf(0.5 + confidence / 2))
    p = jnp.asarray(p)
    scale = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / scale
    half = z * jnp.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / scale
    return centre - half, centre + half


def yield_estimate(
    inner, nominal, error_model, key, windows, wavelengths, *, angles=None, n_samples: int, batch_size=256, confidence=0.95, **kw
) -> YieldResult:
    """Yield of ``inner(thickness)`` (for example a ``SpectrumObservable``) against ``windows``."""
    check_spec(wavelengths, angles, windows)
    obs = SpecObservable(as_callable(inner), jnp.asarray(wavelengths), angles, tuple(windows))
    out = monte_carlo(obs, nominal, error_model, key, n_samples=n_samples, batch_size=batch_size, quantiles=None, **kw)
    return YieldResult(out.mean, *wilson_interval(out.mean, n_samples, confidence), out.n_samples)


def smooth_yield(
    inner, nominal, error_model, key, windows, wavelengths, *, angles=None, n_samples: int, temperature: float, batch_size=256, **kw
) -> Array:
    """A yield with a useful gradient. It tends to the true yield for a small ``temperature`` (a width in R or T)."""
    obs = SpecObservable(as_callable(inner), jnp.asarray(wavelengths), angles, tuple(windows), temperature)
    return monte_carlo(obs, nominal, error_model, key, n_samples=n_samples, batch_size=batch_size, quantiles=None, **kw).mean


def check_spec(wavelengths, angles, windows) -> None:
    """Raise if a window contains no wavelength of the grid or asks for an angle that is not calculated (host side)."""
    wl = np.atleast_1d(np.asarray(wavelengths, float))
    th = np.zeros(1) if angles is None else np.atleast_1d(np.asarray(angles, float))
    for w in windows:
        if isinstance(w, ScalarLimit):
            continue
        if w.lower > w.upper:
            raise ValueError(f"lower limit above the upper limit in {w}")
        if not ((wl >= w.wl_min * (1 - 1e-6)) & (wl <= w.wl_max * (1 + 1e-6))).any():
            raise ValueError(f"no wavelength of the grid lies in the window {w.wl_min:g} to {w.wl_max:g} m")
        if not (np.abs(th - w.angle) <= 1e-6).any():
            raise ValueError(f"angle {w.angle:g} rad is not in the calculated angles {th}")

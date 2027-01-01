"""Graded coatings: rugate and matching profiles, sublayers, mixtures and Fourier synthesis.

Profiles are functions of the optical distance ``x = integral of n dz`` in metres. A sine of period ``wavelength0 / 2`` in ``x`` reflects
at ``wavelength0``: the notch is about ``wavelength0 n_amp / n_avg`` wide and ``tanh^2(pi N n_amp / (2 n_avg))`` high for ``N`` periods.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ..core import coherent
from ..materials.evaluate import nk
from ..optim import Param

__all__ = [
    "FourierResult",
    "apodization",
    "discretize_profile",
    "fourier_synthesis",
    "index_to_fraction",
    "index_variables",
    "optical_to_physical",
    "quintic_step",
    "rugate_profile",
]


def quintic_step(t) -> Array:
    """``10 t^3 - 15 t^4 + 6 t^5`` between 0 and 1, constant outside; slope and curvature vanish at both ends."""
    t = jnp.clip(jnp.asarray(t), 0, 1)
    return t**3 * (10 + t * (6 * t - 15))


def apodization(kind: str, x, length, *, width=0.25) -> Array:
    """Window from 0 to 1 over ``0 <= x <= length``: ``"none"``, ``"gauss"``, ``"hann"`` or ``"quintic"`` (ramps of ``width * length``)."""
    u = jnp.asarray(x) / length
    if kind == "none":
        return jnp.ones_like(u)
    if kind == "gauss":
        return jnp.exp(-0.5 * ((u - 0.5) / width) ** 2)
    if kind == "hann":
        return jnp.sin(jnp.pi * jnp.clip(u, 0, 1)) ** 2
    if kind == "quintic":
        return quintic_step(u / width) * quintic_step((1 - u) / width)
    raise ValueError(f"apodization must be 'none', 'gauss', 'hann' or 'quintic', got {kind!r}")


def rugate_profile(
    x, *, n_avg, n_amp, wavelength0, n_periods, phase=0.0, window="quintic", window_width=0.25, n_incident=None, n_substrate=None, match_length=None
) -> Array:
    """Index at the optical distance ``x``: a windowed sine around ``n_avg`` with optional quintic ramps to the outer media.

    The sine is ``n_periods * wavelength0 / 2`` long. Each ramp adds ``match_length`` (default ``2 wavelength0``) in front of and behind it, so the
    total length is ``rugate_length(...)``: ``n_periods * wavelength0 / 2`` plus one ``match_length`` per given outer index.
    """
    x = jnp.asarray(x)
    length = n_periods * wavelength0 / 2
    ramp = 2 * wavelength0 if match_length is None else match_length
    lead = 0.0 if n_incident is None else ramp
    y = x - lead
    inside = (y >= 0) & (y <= length)
    wave = jnp.where(inside, n_amp * apodization(window, y, length, width=window_width) * jnp.sin(4 * jnp.pi * y / wavelength0 + phase), 0)
    base = n_avg + wave
    if n_incident is not None:
        base = base + (n_incident - n_avg) * (1 - quintic_step(x / ramp))
    if n_substrate is not None:
        base = base + (n_substrate - n_avg) * quintic_step((y - length) / ramp)
    return base


def optical_to_physical(n, optical_thickness) -> Array:
    """Physical thickness of sublayers with index ``n`` and the given optical thickness."""
    return jnp.asarray(optical_thickness) / jnp.asarray(n)


def discretize_profile(n_of_x, x_total, n_sublayers: int) -> tuple[Array, Array]:
    """Cut a profile into sublayers of equal optical thickness: ``(n_j, d_j)`` with ``sum(n_j d_j) = x_total``. The error falls as ``1/K^2``.

    ``tmmax.profiles.graded_stack(n_j, d_j)`` builds the stack.
    """
    dx = jnp.asarray(x_total) / n_sublayers
    n = n_of_x((jnp.arange(n_sublayers) + 0.5) * dx)
    return n, optical_to_physical(n, dx)


def index_to_fraction(n_target, mix, wavelength0, *, n_grid: int = 256) -> Array:
    """Volume fraction ``f`` of a two-component mixture that has the index ``n_target`` at ``wavelength0``; clipped to 0..1.

    ``mix(f)`` returns the material, for example ``lambda f: tmmax.materials.mixture([a, b], [1 - f, f])``. The index must rise or fall steadily.
    """
    f = jnp.linspace(0, 1, n_grid)
    n = jax.vmap(lambda g: jnp.real(nk(mix(g), jnp.asarray(wavelength0, f.dtype))))(f)
    rising = n[-1] >= n[0]
    n, f = jnp.where(rising, n, n[::-1]), jnp.where(rising, f, f[::-1])
    return jnp.interp(jnp.asarray(n_target), n, f)


def index_variables(n0, lower, upper):
    """``(params, specs)`` for ``tmmax.design.refine``-style optimizers that change the index of every sublayer inside the limits."""
    return {"n": jnp.asarray(n0)}, {"n": Param(lower=lower, upper=upper)}


class FourierResult(NamedTuple):
    """``n (n_x,)`` on the doubled optical distance ``x_double = 2 integral n dz``; ``history`` holds the rms error in T per iteration."""

    x_double: Array
    n: Array
    thickness: Array  # (n_x,) physical thickness of the sublayers
    history: Array


def _q_function(T, kind):
    T = jnp.clip(T, 1e-4, 1)
    if kind == "Q1":
        return jnp.sqrt(jnp.maximum(-jnp.log(T), 1e-12))
    return jnp.sqrt(jnp.maximum(0.5 * (1 / T - T), 1e-12))


@partial(jax.jit, static_argnames=("n_iter", "n_x", "kind"))
def _synthesize(target_T, sigma, weight, length, n_in, n_out, lower, upper, step, start, n_iter, n_x, kind):
    x = (jnp.arange(n_x) + 0.5) * length / n_x - length / 2
    dx = length / n_x
    wanted = _q_function(target_T, kind)
    kernel = jnp.exp(2j * jnp.pi * sigma[:, None] * x)

    def spectrum(log_n):
        n = jnp.exp(log_n)
        d = dx / (2 * n)
        grid = jnp.concatenate([jnp.full(1, n_in), n, jnp.full(1, n_out)]).astype(jnp.result_type(n, 1j))
        out = coherent(jnp.broadcast_to(grid, (sigma.shape[0], n_x + 2)), d, 1 / sigma, jnp.zeros((1, sigma.shape[0]), n.dtype), polarization="s")
        return out.r[0], out.t[0], out.T[0]

    def body(log_n, _):
        r, t, T = spectrum(log_n)
        # weak limit, x counted from the middle: r / t = - (1/2) integral of (d ln n / dx) exp(2 pi i sigma x) dx, inverted here for ln n
        change = (wanted - _q_function(T, kind)) * jnp.exp(1j * jnp.angle(r / t))
        dsigma = jnp.gradient(sigma)
        update = jnp.sum((weight * change / (1j * jnp.pi * sigma) * dsigma)[:, None] * jnp.conj(kernel), 0).real * 2
        new = jnp.clip(log_n + step * update, jnp.log(lower), jnp.log(upper))
        error = jnp.sqrt(jnp.sum(weight * (T - target_T) ** 2) / jnp.sum(weight))
        return new, error

    log_n, history = lax.scan(body, jnp.log(start), None, length=n_iter)
    _, _, T = spectrum(log_n)
    final = jnp.sqrt(jnp.sum(weight * (T - target_T) ** 2) / jnp.sum(weight))
    n = jnp.exp(log_n)
    return x + length / 2, n, dx / (2 * n), jnp.append(history, final)


def fourier_synthesis(
    target_T,
    wavenumber,
    *,
    length,
    n_incident=1.0,
    n_substrate=1.5,
    n_start=1.8,
    bounds=(1.35, 2.4),
    q_function="Q1",
    n_iter: int = 40,
    step=1.0,
    weights=None,
    n_x: int = 512,
) -> FourierResult:
    """Graded profile for a wanted transmittance ``target_T`` on ``wavenumber`` (1/m, ascending), after Verly and Dobrowolski, Appl. Opt. 29, 3672 (1990).

    ``length`` is the doubled optical thickness ``2 integral n dz`` in metres: one reflection line needs about 10 wavelengths per percent of width.
    Every step solves the real coating and corrects its spectrum through the first-order Fourier relation. The method proposes a profile; refine it
    with ``tmmax.design`` afterwards. ``weights`` marks the important part of the spectrum.
    """
    if q_function not in ("Q1", "Q2"):
        raise ValueError(f"q_function must be 'Q1' or 'Q2', got {q_function!r}")
    sigma = jnp.asarray(wavenumber, float)
    if np.any(np.diff(np.asarray(wavenumber)) <= 0):
        raise ValueError("wavenumber must ascend")
    weight = jnp.ones_like(sigma) if weights is None else jnp.broadcast_to(jnp.asarray(weights, sigma.dtype), sigma.shape)
    start = jnp.broadcast_to(jnp.asarray(n_start, sigma.dtype), (n_x,))
    numbers = (jnp.asarray(v, sigma.dtype) for v in (length, n_incident, n_substrate, *bounds, step))
    return FourierResult(*_synthesize(jnp.asarray(target_T, sigma.dtype), sigma, weight, *numbers, start, n_iter, n_x, q_function))

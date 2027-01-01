"""Expected signal of an optical monitor while the layers grow.

Layers are listed from the incidence side but deposited from the substrate side, so layer ``N - 1`` grows first and layer 0 last. The chamber is
under vacuum: use :func:`with_ambient`.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from ..api import Stack, make_stack, spectrum, tabulate
from ..core.characteristic import admittance
from ..core.kz import normal_q
from ..materials import resolve_nk
from ..stack import reverse_stack

__all__ = [
    "Chart",
    "MonitorConfig",
    "admittance_update",
    "find_extremum",
    "growth_state",
    "level_crossing",
    "monitor_signal",
    "monitoring_chart",
    "monitoring_curve",
    "partial_stack",
    "turning_point_thickness",
    "with_ambient",
]


class MonitorConfig(NamedTuple):
    """One monitor. ``side="back"`` sends the light through the substrate (the exit medium of the stack)."""

    wavelength: float
    angle: float = 0.0  # radians, in the medium where the light comes from
    polarization: str = "s"
    quantity: str = "T"
    side: str = "front"


class Chart(NamedTuple):
    """Signal during the whole run, in deposition order."""

    d_cum: Array  # (N P,) metres deposited so far
    signal: Array  # (N P,)
    layer: Array  # (N P,) number of the growing layer in the stack
    d_layer: Array  # (N, P) growth grid of each layer, in deposition order


def with_ambient(stack: Stack, ambient=1.0) -> Stack:
    """Replace the incidence medium, for example by the vacuum of the chamber (host side)."""
    m = make_stack([ambient, ambient], []).materials[0]
    return dataclasses.replace(stack, materials=(*stack.materials, m), layout=stack.layout.at[0].set(len(stack.materials)))


def partial_stack(stack: Stack, layer, d_grow, *, n_deposited=None) -> Stack:
    """The coating while ``layer`` has the thickness ``d_grow``: later layers have thickness 0 and earlier ones are complete.

    ``n_deposited`` keeps only so many of the finished layers below (a fresh witness chip). The shape never changes, so nothing compiles again.
    """
    index = jnp.arange(stack.n_layers)
    done = index > layer
    if n_deposited is not None:
        done &= index <= layer + n_deposited
    return stack.with_thickness(jnp.where(index == layer, d_grow, jnp.where(done, stack.thickness, 0)))


@partial(jax.jit, static_argnames=("polarization", "quantity", "side"))
def _signal(stack, wavelength, angle, polarization, quantity, side):
    s = stack if side == "front" else reverse_stack(stack)
    return getattr(spectrum(s, wavelength[None], angle[None], polarization=polarization), quantity)[0, 0]


def _args(monitor):
    if monitor.quantity not in ("R", "T") or monitor.side not in ("front", "back"):
        raise ValueError("a monitor measures quantity='R' or 'T' from side='front' or 'back'")
    return jnp.asarray(monitor.wavelength, float), jnp.asarray(monitor.angle, float), monitor.polarization, monitor.quantity, monitor.side


def monitoring_curve(stack: Stack, layer, d_grid, monitor: MonitorConfig, *, n_deposited=None) -> Array:
    """Signal ``(P,)`` while ``layer`` grows through the thicknesses ``d_grid``. Layers below it have the thicknesses of ``stack``."""
    args = _args(monitor)
    stack = tabulate(stack, args[0][None])
    return jax.vmap(lambda d: _signal(partial_stack(stack, layer, d, n_deposited=n_deposited), *args))(jnp.asarray(d_grid))


def monitoring_chart(stack: Stack, monitor: MonitorConfig, *, points_per_layer: int = 200, grid_factor=1.0) -> Chart:
    """Signal of the whole run. ``grid_factor=1.2`` continues every curve 20 % past the design thickness."""
    n = stack.n_layers
    order = jnp.arange(n - 1, -1, -1)
    u = jnp.linspace(0, 1, points_per_layer) * grid_factor
    d = stack.thickness[order][:, None] * u
    signal = lax.map(lambda x: monitoring_curve(stack, x[0], x[1], monitor), (order, d))
    before = jnp.concatenate([jnp.zeros(1, d.dtype), jnp.cumsum(stack.thickness[order])[:-1]])
    return Chart((before[:, None] + d).ravel(), signal.ravel(), jnp.repeat(order, points_per_layer), d)


def admittance_update(bc, eta, delta) -> Array:
    """Grow a layer of admittance ``eta`` and phase ``delta`` on the pair ``bc = (B, C)``; a bare substrate is ``(1, eta_exit)``.

    Textbooks write ``+i`` here because they use ``N = n - i k``.
    """
    B, C = bc[..., 0], bc[..., 1]
    c, s = jnp.cos(delta), jnp.sin(delta)
    return jnp.stack([c * B - 1j * s / eta * C, -1j * eta * s * B + c * C], -1)


def monitor_signal(bc, eta_in, eta_exit, quantity: str) -> Array:
    """Reflectance or transmittance from ``(B, C)``."""
    B, C = bc[..., 0], bc[..., 1]
    bottom = jnp.abs(eta_in * B + C) ** 2
    if quantity == "R":
        return jnp.abs(eta_in * B - C) ** 2 / bottom
    return 4 * jnp.real(eta_in) * jnp.real(eta_exit) / bottom


def growth_state(stack: Stack, monitor: MonitorConfig) -> tuple[Array, Array, Array]:
    """``(eta (N+2,), q (N+2,), k0)`` for the closed-form engine: admittances at the monitor wavelength. Front side only."""
    wl = jnp.asarray(monitor.wavelength, float)
    n = resolve_nk(stack.materials, stack.layout, wl[None])[0]
    q = normal_q(n, jnp.real(n[0]) * jnp.sin(monitor.angle))
    return admittance(n, q, monitor.polarization), q, 2 * jnp.pi / wl


def turning_point_thickness(Y, eta, q, wavelength, order: int = 1) -> Array:
    """Thickness of the ``order``-th extremum of the signal of a lossless layer growing on the admittance ``Y = C / B``.

    The signal turns where the admittance becomes real: ``tan(2 delta) = 2 eta Im(Y) / (eta^2 - |Y|^2)``. Extrema repeat every quarter wave.
    """
    eta, Y = jnp.real(eta), jnp.asarray(Y)
    twice = jnp.arctan2(2 * eta * jnp.imag(Y), eta**2 - jnp.abs(Y) ** 2)
    delta = jnp.mod(twice / 2, jnp.pi / 2)
    delta = jnp.where(delta < 1e-3, delta + jnp.pi / 2, delta) + (order - 1) * jnp.pi / 2
    return delta * wavelength / (2 * jnp.pi * jnp.real(q))


def find_extremum(d_grid, signal, *, order: int = 1) -> tuple[Array, Array]:
    """``(thickness, signal)`` of the ``order``-th turning point of a sampled curve, refined with a parabola; NaN when there is none."""
    slope = jnp.diff(signal)
    turn = slope[:-1] * slope[1:] < 0
    found = jnp.cumsum(turn) >= order
    i = jnp.argmax(found) + 1
    a, b, c = signal[i - 1], signal[i], signal[i + 1]
    bend = a - 2 * b + c
    shift = (a - c) / (2 * jnp.where(bend == 0, 1, bend))
    ok = found.any()
    return jnp.where(ok, d_grid[i] + shift * (d_grid[i + 1] - d_grid[i]), jnp.nan), jnp.where(ok, b - (a - c) * shift / 4, jnp.nan)


def level_crossing(d_grid, signal, level, *, order: int = 1) -> Array:
    """Thickness where the sampled curve crosses ``level`` for the ``order``-th time; NaN when it does not."""
    a, b = signal[:-1] - level, signal[1:] - level
    hit = jnp.cumsum(a * b <= 0) >= order
    i = jnp.argmax(hit)
    gap = a[i] - b[i]
    return jnp.where(hit.any(), d_grid[i] + a[i] / jnp.where(gap == 0, 1, gap) * (d_grid[i + 1] - d_grid[i]), jnp.nan)

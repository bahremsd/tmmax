"""Simulated runs with a monochromatic optical monitor.

Every layer is stopped by the signal of what lies below it, so an error of one layer moves the stopping point of the next. Such errors are correlated
and compensate each other in part (A. V. Tikhonravov et al., Appl. Opt. 50, C75 (2011)).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from ..api import Stack
from ..core.characteristic import admittance
from ..core.kz import normal_q
from ..materials import resolve_nk
from .deposition import ControlResult
from .errors import AbsoluteNormal, sample_thicknesses
from .monitoring import admittance_update, monitor_signal

__all__ = [
    "MonitorPlan",
    "MonitoredControl",
    "RunConditions",
    "RunResult",
    "SelfCompensation",
    "check_plan",
    "self_compensation_ratio",
    "simulate_monochromatic_run",
    "simulate_runs",
]

STRATEGIES = ("turning_point", "level")


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["wavelength", "angle", "threshold"],
    meta_fields=["strategy", "quantity", "polarization", "chip_start", "grid_points", "grid_factor"],
)
@dataclass(frozen=True, eq=False)
class MonitorPlan:
    """How every layer is stopped.

    ``wavelength`` is a number or one value per layer. ``strategy`` is ``"turning_point"`` (stop once the signal has come back by ``threshold`` after the
    extremum that lies next to the design thickness) or ``"level"`` (stop at the signal that the design has there), or one name per layer.
    ``chip_start`` lists layers that start on a fresh witness chip.
    """

    wavelength: Any
    angle: Any = 0.0
    threshold: Any = 0.0
    strategy: str | tuple[str, ...] = "turning_point"
    quantity: str = "T"
    polarization: str = "s"
    chip_start: tuple[int, ...] = ()
    grid_points: int = 400
    grid_factor: float = 1.8


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["signal_noise", "chip_offset", "overshoot_mean", "overshoot_sigma", "index_dn"],
    meta_fields=["folded"],
)
@dataclass(frozen=True, eq=False)
class RunConditions:
    """Imperfections of a run. Signals are fractions of 1, overshoots metres (deposition rate times shutter delay)."""

    signal_noise: Any = 0.0  # error of the stop decision
    chip_offset: Any = 0.0  # calibration error, the same for all layers of a chip
    overshoot_mean: Any = 0.0
    overshoot_sigma: Any = 0.0
    index_dn: Any = None  # (n_slots,) true relative index errors that the plan does not know
    folded: bool = False  # True: the random overshoot is never negative


class RunResult(NamedTuple):
    """One simulated run with monitoring: thicknesses, signal and index scale."""

    thickness: Array  # (N,) produced thicknesses in metres, incidence side first
    signal: Array  # (N,) signal at the stop
    index_scale: Array  # (n_slots,)


def _media(stack, plan, dn):
    """Admittances and wavevectors ``(N, N+2)`` at the monitor wavelength of every layer."""
    wl = jnp.broadcast_to(jnp.asarray(plan.wavelength, stack.thickness.dtype), (stack.n_layers,))
    n = resolve_nk(stack.materials, stack.layout, wl)
    if dn is not None:
        n = jnp.real(n) * (1 + jnp.asarray(dn)[stack.layout]) + 1j * jnp.imag(n)
    q = normal_q(n, jnp.real(n[:, 0]) * jnp.sin(plan.angle))
    return admittance(n, q, plan.polarization), q * (2 * jnp.pi / wl)[:, None]


def _below(eta, kz, thickness, keep):
    """``(B, C)`` of the finished layers: ``keep`` marks what lies on this chip."""
    layers = eta[1:-1], kz[1:-1] * jnp.where(keep, thickness, 0)
    bc = jnp.stack([jnp.ones_like(eta[-1]), eta[-1]])
    bc, _ = lax.scan(lambda bc, x: (admittance_update(bc, *x), None), bc, layers, reverse=True)
    return bc


def _curve(bc, eta, kz, k, grid, quantity):
    grown = admittance_update(bc, eta[k + 1], kz[k + 1] * grid)
    return monitor_signal(grown, eta[0], eta[-1], quantity)


def _nearest(position, valid, goal):
    """Index of the valid entry whose position is closest to ``goal``."""
    return jnp.argmin(jnp.where(valid, jnp.abs(position - goal), jnp.inf))


def _extremum(grid, s, goal, kind):
    """``(position, value, found)`` of the turning point next to ``goal``; ``kind`` +1 looks for maxima, -1 for minima, 0 for both."""
    a, b, c = s[:-2], s[1:-1], s[2:]
    bend = a - 2 * b + c
    turn = (b - a) * (c - b) <= 0
    turn &= jnp.where(kind == 0, bend != 0, jnp.sign(bend) == -kind)
    shift = jnp.clip((a - c) / (2 * jnp.where(bend == 0, 1, bend)), -1, 1)
    h = grid[1] - grid[0]
    place = grid[1:-1] + shift * h
    i = _nearest(place, turn, goal)
    return place[i], (b - (a - c) * shift / 4)[i], -jnp.sign(bend[i]), turn.any()


def _crossing(grid, s, level, goal, slope):
    a, b = s[:-1] - level, s[1:] - level
    hit = (a * b <= 0) & (a != b) & jnp.where(slope == 0, True, jnp.sign(b - a) == slope)
    place = grid[:-1] + a / jnp.where(a == b, 1, a - b) * (grid[1:] - grid[:-1])
    i = _nearest(place, hit, goal)
    return place[i], hit.any()


def _targets(stack, plan, eta, kz, keep):
    """From the design: signal at the end of every layer, slope there, and the kind of the turning point next to it."""
    n = stack.n_layers

    def one(k):
        d = stack.thickness[k]
        grid = d * plan.grid_factor * jnp.linspace(0, 1, plan.grid_points)
        bc = _below(eta[k], kz[k], stack.thickness, keep[k])
        s = _curve(bc, eta[k], kz[k], k, grid, plan.quantity)
        level = _curve(bc, eta[k], kz[k], k, d, plan.quantity)
        slope = jnp.sign(jax.grad(lambda x: _curve(bc, eta[k], kz[k], k, x, plan.quantity))(d))
        place, _, kind, found = _extremum(grid, s, d, 0)
        return level, slope, jnp.where(found, kind, 0), jnp.where(found, place - d, jnp.nan)

    return jax.vmap(one)(jnp.arange(n))


def _chips(stack, plan):
    """``keep[k, j]``: layer ``j`` lies on the chip that is watched while layer ``k`` grows."""
    j = jnp.arange(stack.n_layers)
    starts = jnp.asarray([stack.n_layers - 1, *plan.chip_start])
    first = jax.vmap(lambda k: jnp.min(jnp.where(starts >= k, starts, stack.n_layers)))(j)  # deposition runs from high to low numbers
    return (j[None] > j[:, None]) & (j[None] <= first[:, None]), first


@partial(jax.jit, static_argnames=())
def _run(stack, plan, conditions, key):
    n, dtype = stack.n_layers, stack.thickness.dtype
    names = (plan.strategy,) * n if isinstance(plan.strategy, str) else plan.strategy
    is_level = jnp.asarray([s == "level" for s in names])
    keep, chip = _chips(stack, plan)
    level, slope, kind, _ = _targets(stack, plan, *_media(stack, plan, None), keep)
    eta, kz = _media(stack, plan, conditions.index_dn)
    k_noise, k_chip, k_shutter = jax.random.split(key, 3)
    noise = conditions.signal_noise * jax.random.normal(k_noise, (n,), dtype)
    offset = conditions.chip_offset * jax.random.normal(k_chip, (n + 1,), dtype)[chip]
    late = conditions.overshoot_sigma * jax.random.normal(k_shutter, (n,), dtype)
    late = conditions.overshoot_mean + (jnp.abs(late) if conditions.folded else late)

    def layer(d, k):
        nominal = stack.thickness[k]
        bc = _below(eta[k], kz[k], d, keep[k])
        grid = nominal * plan.grid_factor * jnp.linspace(0, 1, plan.grid_points, dtype=dtype)
        curve = lambda x: _curve(bc, eta[k], kz[k], k, x, plan.quantity)
        s = curve(grid)
        place, value, turn, found = _extremum(grid, s, nominal, kind[k])
        # turning point: first point behind it where the signal has come back by the threshold plus the error of the reading
        back = jnp.maximum(plan.threshold + noise[k], 0)
        gone = (grid >= place) & (jnp.abs(s - value) >= back)
        i = jnp.clip(jnp.argmax(gone), 1, plan.grid_points - 1)
        x0, x1 = jnp.maximum(grid[i - 1], place), grid[i]
        r0, r1 = jnp.abs(curve(x0) - value), jnp.abs(s[i] - value)
        u = jnp.where(r1 > r0, (jnp.sqrt(back) - jnp.sqrt(r0)) / jnp.where(r1 > r0, jnp.sqrt(r1) - jnp.sqrt(r0), 1), 0)  # a parabola near the top
        turned = jnp.where(back > 0, jnp.where(gone.any(), x0 + jnp.clip(u, 0, 1) * (x1 - x0), grid[-1]), place)
        crossed, reached = _crossing(grid, s, level[k] + noise[k] + offset[k], nominal, slope[k])
        near, _, _, any_turn = _extremum(grid, s, nominal, 0)
        by_level = jnp.where(reached, crossed, jnp.where(any_turn, near, nominal))  # a level that is never reached: stop at the turn
        stop = jnp.where(is_level[k], by_level, jnp.where(found, turned, nominal))
        stop = jnp.maximum(stop + late[k], 0)
        return d.at[k].set(stop), curve(stop)

    order = jnp.arange(n - 1, -1, -1)
    d, signal = lax.scan(layer, jnp.zeros(n, dtype), order)
    dn = jnp.zeros(len(stack.materials), dtype) if conditions.index_dn is None else jnp.asarray(conditions.index_dn, dtype)
    return RunResult(d, signal[::-1], dn)


def simulate_monochromatic_run(stack: Stack, plan: MonitorPlan, conditions: RunConditions, key) -> RunResult:
    """One run. The stack is the design in the chamber, so its incidence medium should be vacuum (``with_ambient``). Pure."""
    return _run(stack, plan, conditions, key)


@partial(jax.jit, static_argnames=("n_runs", "chunk_size"))
def _runs(stack, plan, conditions, key, n_runs, chunk_size):
    one = lambda i: _run(stack, plan, conditions, jax.random.fold_in(key, i))
    return lax.map(one, jnp.arange(n_runs), batch_size=min(chunk_size, n_runs))


def simulate_runs(stack: Stack, plan: MonitorPlan, conditions: RunConditions, key, *, n_runs: int, chunk_size: int = 64) -> RunResult:
    """Many runs; every field gets a leading axis ``n_runs``. Run ``i`` depends only on ``(key, i)``."""
    return _runs(stack, plan, conditions, key, n_runs, chunk_size)


def check_plan(stack: Stack, plan: MonitorPlan, *, tolerance: float = 0.1) -> list[str]:
    """Problems of a plan in words (host side): layers without a turning point near their end, or levels in a flat part of the signal."""
    names = (plan.strategy,) * stack.n_layers if isinstance(plan.strategy, str) else plan.strategy
    if len(names) != stack.n_layers or not set(names) <= set(STRATEGIES):
        raise ValueError(f"strategy needs one of {STRATEGIES} or a tuple of {stack.n_layers} of them")
    eta, kz = _media(stack, plan, None)
    keep, _ = _chips(stack, plan)
    _, _, _, distance = _targets(stack, plan, eta, kz, keep)
    out = []
    for k, name in enumerate(names):
        off = abs(float(distance[k])) / max(float(stack.thickness[k]), 1e-30)
        if name == "turning_point" and not off <= tolerance:
            out.append(f"layer {k}: no turning point within {tolerance:.0%} of the design thickness; use strategy 'level'")
        if name == "level" and off <= 0.02:
            out.append(f"layer {k}: the signal is flat at the end of the layer; use strategy 'turning_point' or another wavelength")
    return out


class SelfCompensation(NamedTuple):
    """Comparison of correlated with independent thickness errors."""

    ratio: Array  # below 1: the monitored errors do less harm than independent errors of the same size
    mean_correlated: Array
    mean_uncorrelated: Array


def self_compensation_ratio(runs: RunResult, stack: Stack, merit, key, *, n_uncorrelated: int | None = None) -> SelfCompensation:
    """Mean change of ``merit(thickness)`` in the runs over the change from independent normal errors with the same rms per layer."""
    d0 = stack.thickness
    rms = jnp.sqrt(jnp.mean((runs.thickness - d0) ** 2, 0))
    n = runs.thickness.shape[0] if n_uncorrelated is None else n_uncorrelated
    free = sample_thicknesses(AbsoluteNormal(rms), key, d0, n_samples=n)
    change = lambda d: jnp.mean(jnp.abs(lax.map(merit, d, batch_size=64) - merit(d0)))
    a, b = change(runs.thickness), change(free)
    return SelfCompensation(a / b, a, b)


class MonitoredControl(NamedTuple):
    """Optical monitoring as the ``control`` of a :class:`~tmmax.manufacturing.Process`."""

    plan: MonitorPlan
    conditions: RunConditions

    def run(self, key, stack: Stack) -> ControlResult:
        out = _run(stack, self.plan, self.conditions, key)
        return ControlResult(out.thickness, out.index_scale, out.signal)

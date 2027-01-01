"""Simulated runs with a broadband monitor: a spectrum is measured at every step and compared with the design (MFG-14)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax

from ...api import Stack
from ...core.characteristic import admittance
from ...core.kz import normal_q
from ...manufacturing.monitoring import admittance_update, monitor_signal
from ...manufacturing.monochromatic import RunConditions, RunResult
from ...materials import resolve_nk

__all__ = ["BroadbandPlan", "simulate_broadband_run", "simulate_broadband_runs", "thickness_estimate"]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["wavelengths", "weights", "angle"],
    meta_fields=["quantity", "polarization", "criterion", "window", "n_steps", "gn_steps"],
)
@dataclass(frozen=True, eq=False)
class BroadbandPlan:
    """``criterion="discrepancy"`` stops where the measured spectrum is closest to the design spectrum of the finished layer; ``"estimate"`` stops
    when the fitted thickness reaches the design thickness. ``window`` is the searched part of the nominal thickness on both sides."""

    wavelengths: Any
    weights: Any = None
    angle: Any = 0.0
    quantity: str = "T"
    polarization: str = "s"
    criterion: str = "discrepancy"
    window: float = 0.3
    n_steps: int = 200
    gn_steps: int = 3


def _media(stack, plan, dn):
    wl = jnp.asarray(plan.wavelengths, stack.thickness.dtype)
    n = resolve_nk(stack.materials, stack.layout, wl)
    if dn is not None:
        n = jnp.real(n) * (1 + jnp.asarray(dn)[stack.layout]) + 1j * jnp.imag(n)
    q = normal_q(n, jnp.real(n[:, 0]) * jnp.sin(plan.angle))
    return admittance(n, q, plan.polarization), q * (2 * jnp.pi / wl)[:, None]


def _signal(bc, eta, kz, k, d, quantity):
    """``(..., n_wl)`` for thicknesses ``d (...)``."""
    grown = admittance_update(bc, eta[:, k + 1], kz[:, k + 1] * jnp.asarray(d)[..., None])
    return monitor_signal(grown, eta[:, 0], eta[:, -1], quantity)


def thickness_estimate(measured, model, d0, weights, steps: int = 3) -> Array:
    """Least-squares thickness of one layer from a measured spectrum: ``steps`` Gauss-Newton steps on ``model(d) (n_wl,)`` from ``d0``."""

    def step(d, _):
        value, slope = jax.jvp(model, (d,), (jnp.ones_like(d),))
        return d + jnp.sum(weights * slope * (measured - value)) / jnp.sum(weights * slope**2), None

    return lax.scan(step, d0, None, length=steps)[0]


@jax.jit
def _run(stack, plan, conditions, key):
    n, dtype = stack.n_layers, stack.thickness.dtype
    if plan.criterion not in ("discrepancy", "estimate"):
        raise ValueError(f"criterion must be 'discrepancy' or 'estimate', got {plan.criterion!r}")
    eta0, kz0 = _media(stack, plan, None)
    eta, kz = _media(stack, plan, conditions.index_dn)
    n_wl = eta.shape[0]
    w = jnp.ones(n_wl, dtype) if plan.weights is None else jnp.asarray(plan.weights, dtype)
    k_noise, k_shutter = jax.random.split(key)
    late = conditions.overshoot_sigma * jax.random.normal(k_shutter, (n,), dtype)
    late = conditions.overshoot_mean + (jnp.abs(late) if conditions.folded else late)
    u = jnp.linspace(-plan.window, plan.window, plan.n_steps, dtype=dtype)

    def layer(carry, k):
        bc, bc0 = carry  # finished part as it is, and as designed
        nominal = stack.thickness[k]
        grid = nominal * (1 + u)
        noise = conditions.signal_noise * jax.random.normal(jax.random.fold_in(k_noise, k), (plan.n_steps, n_wl), dtype)
        measured = _signal(bc, eta, kz, k, grid, plan.quantity) + noise
        model = lambda d: _signal(bc0, eta0, kz0, k, d, plan.quantity)
        if plan.criterion == "discrepancy":
            D = jnp.sum(w * (measured - model(nominal)) ** 2, -1)
            # smooth cubic through the points around the minimum: single points are noisy
            i = jnp.argmin(D)
            x = (u - u[i]) / plan.window
            near = jnp.exp(-0.5 * (x / 0.15) ** 2)
            powers = jnp.stack([jnp.ones_like(x), x, x**2, x**3], -1)
            a = jnp.linalg.solve(powers.T @ (near[:, None] * powers), powers.T @ (near * D / jnp.max(D)))
            root = a[2] ** 2 - 3 * a[1] * a[3]
            ok = (a[2] > 0) & (root > 0)
            shift = jnp.where(ok, -a[1] / jnp.where(ok, a[2] + jnp.sqrt(jnp.where(ok, root, 1)), 1), 0) * plan.window
            stop = nominal * (1 + jnp.clip(u[i] + shift, -plan.window, plan.window))
        else:
            found = jax.vmap(lambda m, d: thickness_estimate(m, model, d, w, plan.gn_steps))(measured, grid)
            gap = found - nominal
            i = jnp.clip(jnp.argmax(gap >= 0), 1, plan.n_steps - 1)
            step = gap[i] - gap[i - 1]
            stop = grid[i - 1] - gap[i - 1] / jnp.where(step == 0, 1, step) * (grid[i] - grid[i - 1])
            stop = jnp.where((gap >= 0).any(), jnp.clip(stop, grid[i - 1], grid[i]), grid[-1])
        stop = jnp.maximum(stop + late[k], 0)
        grow = lambda bc, e, q, d: admittance_update(bc, e[:, k + 1], q[:, k + 1] * d)
        end = _signal(bc, eta, kz, k, stop, plan.quantity)
        return (grow(bc, eta, kz, stop), grow(bc0, eta0, kz0, nominal)), (stop, jnp.sum(w * end) / jnp.sum(w))

    start = tuple(jnp.stack([jnp.ones_like(e[:, -1]), e[:, -1]], -1) for e in (eta, eta0))
    _, (d, signal) = lax.scan(layer, start, jnp.arange(n - 1, -1, -1))
    dn = jnp.zeros(len(stack.materials), dtype) if conditions.index_dn is None else jnp.asarray(conditions.index_dn, dtype)
    return RunResult(d[::-1], signal[::-1], dn)


def simulate_broadband_run(stack: Stack, plan: BroadbandPlan, conditions: RunConditions, key) -> RunResult:
    """One run; ``signal`` of the result is the mean of the spectrum at the stop. Pure."""
    return _run(stack, plan, conditions, key)


def simulate_broadband_runs(stack: Stack, plan: BroadbandPlan, conditions: RunConditions, key, *, n_runs: int, chunk_size: int = 32) -> RunResult:
    """Many runs, with a leading axis ``n_runs``."""
    one = lambda i: _run(stack, plan, conditions, jax.random.fold_in(key, i))
    return lax.map(one, jnp.arange(n_runs), batch_size=min(chunk_size, n_runs))

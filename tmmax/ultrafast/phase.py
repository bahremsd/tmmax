"""Exact derivatives of the phase of a complex amplitude, without unwrapping and without finite differences.

For ``a(w) = |a| exp(i phi)`` the derivatives of ``log a`` give ``phi' = Im(a'/a)`` and so on. With the time factor ``exp(-i w t)`` the group
delay is ``GD = + d phi / d w``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

__all__ = ["PhaseDerivatives", "derivative_tower", "from_tower", "phase_derivatives", "unwrap_phase"]


class PhaseDerivatives(NamedTuple):
    """Phase in rad (wrapped), its derivatives in fs, fs^2, fs^3, fs^4, and ``|a|^2``. Orders not asked for are ``None``."""

    phase: Array
    gd: Array
    gdd: Array | None
    tod: Array | None
    fod: Array | None
    power: Array


def derivative_tower(fn, x, order: int) -> tuple:
    """``(f, f', ..., f^(order))`` of a function of one real number, by nested forward mode. ``order`` is static."""

    def raise_order(tower):
        def higher(x):
            values, slopes = jax.jvp(tower, (x,), (jnp.ones_like(x),))
            return (*values, slopes[-1])

        return higher

    tower = lambda x: (fn(x),)  # noqa: E731
    for _ in range(order):
        tower = raise_order(tower)
    return tower(jnp.asarray(x))


def from_tower(tower, *, min_power=0.0) -> PhaseDerivatives:
    """Phase derivatives from ``(a, a', a'', ...)``; NaN where ``|a|^2 <= min_power``."""
    a = tower[0]
    power = jnp.real(a) ** 2 + jnp.imag(a) ** 2
    ok = power > min_power
    safe = jnp.where(ok, a, 1)
    ratio = [jnp.where(ok, d, 0) / safe for d in tower[1:]]
    logs = []  # derivatives of log a
    if ratio:
        logs.append(ratio[0])
    if len(ratio) > 1:
        logs.append(ratio[1] - logs[0] ** 2)
    if len(ratio) > 2:
        logs.append(ratio[2] - 3 * logs[0] * logs[1] - logs[0] ** 3)
    if len(ratio) > 3:
        l1, l2, l3 = logs
        logs.append(ratio[3] - 4 * l1 * l3 - 3 * l2**2 - 6 * l1**2 * l2 - l1**4)
    parts = [jnp.where(ok, jnp.imag(value), jnp.nan) for value in logs] + [None] * (4 - len(logs))
    return PhaseDerivatives(jnp.angle(a), *parts, power)


def phase_derivatives(amplitude_fn, omega, *args, order: int = 2, min_power=0.0) -> PhaseDerivatives:
    """GD, GDD, TOD and FOD of ``amplitude_fn(omega, *args)`` at every ``omega``. Pure; ``order`` (1 to 4) is static.

    ``amplitude_fn`` takes a scalar frequency in rad/fs and returns a complex array. Every dependence on frequency must sit inside it,
    the refractive index included. Points with ``|a|^2 <= min_power`` have no phase and return NaN with a finite gradient.
    """
    if order not in (1, 2, 3, 4):
        raise ValueError(f"order must be 1, 2, 3 or 4, got {order!r}")
    omega = jnp.asarray(omega)

    def one(w):
        return from_tower(derivative_tower(lambda x: amplitude_fn(x, *args), w, order), min_power=min_power)

    return one(omega) if omega.ndim == 0 else jax.vmap(one, out_axes=-1)(omega)


def unwrap_phase(phase, axis: int = -1) -> Array:
    """Continuous phase for plots. The derivatives never need it."""
    return jnp.unwrap(phase, axis=axis)

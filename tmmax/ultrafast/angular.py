"""Phase against angle: the lateral (Goos-Haenchen) shift of a reflected beam."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..core.types import PolPair
from ..materials import resolve_nk
from ..stack import Stack
from .dispersion import _check_static, amplitude
from .phase import phase_derivatives
from .units import wavelength_to_omega

__all__ = ["AngularPhase", "angular_phase", "lateral_shift", "phase_slope"]


class AngularPhase(NamedTuple):
    """Arrays ``(n_angles, n_wl)``."""

    xi: Array  # in-plane wavevector n0 sin(theta)
    phase: Array  # rad, wrapped
    dphi_dxi: Array
    shift: Array  # metres along the surface, positive in the direction of the incoming in-plane wavevector
    power: Array
    valid: Array  # False at a critical angle and where there is no light


def phase_slope(fn, x, *args) -> tuple[Array, Array]:
    """``(d phase / d x, |a|^2)`` of ``a = fn(x, *args)`` for one real number ``x``. Pure."""
    d = phase_derivatives(fn, x, *args, order=1)
    return d.gd, d.power


@partial(jax.jit, static_argnames=("polarization", "side", "quantity"))
def angular_phase(
    stack: Stack,
    wavelengths,
    angles=None,
    *,
    xi=None,
    polarization="s",
    side="front",
    quantity="r",
    min_power=1e-6,
    crit_margin=1e-3,
) -> AngularPhase | PolPair:
    """Phase derivative with respect to the in-plane wavevector, and the beam shift ``-(1/k0) d phase / d xi``. Pure.

    ``crit_margin`` marks points closer than this (in ``xi``) to the index of an outer medium as not valid; the derivative
    diverges there.
    """
    _check_static(stack, polarization, side, quantity, (1,), "nested")
    if polarization == "both":
        kw = {"xi": xi, "side": side, "quantity": quantity, "min_power": min_power, "crit_margin": crit_margin}
        return PolPair(*(angular_phase(stack, wavelengths, angles, polarization=p, **kw) for p in "sp"))
    if (angles is None) == (xi is None):
        raise ValueError("give angles or xi, exactly one of them")
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    index = jnp.real(resolve_nk(stack.materials, stack.layout, wl))
    n0 = index[:, -1 if side == "back" else 0]
    grid = jnp.atleast_1d(jnp.asarray(angles if xi is None else xi))
    x = (jnp.sin(grid)[:, None] * n0) if xi is None else jnp.broadcast_to(grid[:, None], (grid.shape[0], wl.shape[0]))

    def one(x_, w):
        d = phase_derivatives(lambda v: amplitude(w, stack, None, v, polarization, side, quantity), x_, order=1)
        return d.phase, d.gd, d.power

    phase, slope, power = jax.vmap(jax.vmap(one), (0, None))(x, wavelength_to_omega(wl))
    distance = jnp.minimum(jnp.abs(x - index[:, 0]), jnp.abs(x - index[:, -1]))
    valid = (power > min_power) & (distance > crit_margin) & jnp.isfinite(slope)
    return AngularPhase(x, phase, slope, -slope * wl / (2 * jnp.pi), power, valid)


def lateral_shift(stack: Stack, wavelengths, angles=None, **kw) -> Array:
    """Beam shift along the surface in metres, NaN where :class:`AngularPhase` says it is not valid. For plots."""
    out = angular_phase(stack, wavelengths, angles, **kw)
    show = lambda a: jnp.where(a.valid, a.shift, jnp.nan)  # noqa: E731
    return PolPair(show(out.s), show(out.p)) if isinstance(out, PolPair) else show(out)  # type: ignore[return-value]

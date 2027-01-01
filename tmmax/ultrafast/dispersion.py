"""Phase, GD, GDD, TOD and FOD of a multilayer."""

from __future__ import annotations

import warnings
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..core import coherent_point
from ..core.interfaces import stack_interfaces
from ..core.kz import normal_q
from ..core.types import PolPair
from ..materials import Gridded, nk, resolve_nk
from ..materials.smooth import check_smooth_for_derivatives
from ..stack import Stack
from ..validate import check_incidence
from ._taylor import stack_series
from .advice import precision_advice
from .phase import derivative_tower, from_tower
from .units import omega_to_wavelength, wavelength_to_omega

__all__ = ["Dispersion", "check_dispersion", "dispersion", "dispersion_at"]

_FIELDS = {("front", "r"): "r", ("front", "t"): "t", ("back", "r"): "r_back", ("back", "t"): "t_back"}
_SLOT = {"r": 0, "t": 1, "r_back": 2, "t_back": 3}


class Dispersion(NamedTuple):
    """Arrays ``(n_angles, n_omega)``; ``omega`` and ``wavelength`` are ``(n_omega,)``. Orders not asked for are ``None``."""

    omega: Array  # rad/fs
    wavelength: Array  # metres
    phase: Array  # rad, wrapped
    gd: Array  # fs
    gdd: Array | None  # fs^2
    tod: Array | None  # fs^3
    fod: Array | None  # fs^4
    power: Array  # R or T as in spectrum()


def _media(omega, stack, angle, xi, side):
    """``(nk, xi, q0)`` at one frequency; the angle is held fixed, so xi follows the index of the incidence medium."""
    index = resolve_nk(stack.materials, stack.layout, omega_to_wavelength(omega)[None])[0]
    if xi is not None:
        return index, xi, None
    n0 = index[-1 if side == "back" else 0]
    return index, jnp.sin(angle) * n0, (None if side == "back" else jnp.cos(angle) * n0)


def amplitude(omega, stack: Stack, angle, xi, polarization: str, side: str, quantity: str) -> Array:
    """The complex coefficient of a stack at one frequency and angle; the material indices are evaluated inside."""
    index, x, q0 = _media(omega, stack, angle, xi, side)
    outputs = frozenset({"rt"} if side == "front" else {"rt", "back"})
    res = coherent_point(index, stack.thickness, omega_to_wavelength(omega), x, q0=q0, polarization=polarization, outputs=outputs)
    return getattr(res, _FIELDS[side, quantity])


def _power(omega, stack, angle, xi, polarization, side, quantity):
    index, x, q0 = _media(omega, stack, angle, xi, side)
    outputs = frozenset({"rt"} if side == "front" else {"rt", "back"})
    res = coherent_point(index, stack.thickness, omega_to_wavelength(omega), x, q0=q0, polarization=polarization, outputs=outputs)
    return getattr(res, quantity.upper() + ("" if side == "front" else "_back"))


def _taylor_tower(omega, stack, angle, xi, polarization, side, quantity, order):
    def layers(w):
        index, x, q0 = _media(w, stack, angle, xi, side)
        k0 = 2 * jnp.pi / omega_to_wavelength(w)
        dtype = jnp.result_type(index, x, 1j)
        index = index.astype(dtype)
        q = normal_q(index, jnp.asarray(x), q0=q0).astype(dtype)
        return stack_interfaces(index, q, k0, polarization=polarization), jnp.exp(1j * k0 * stack.thickness * q[1:-1])

    values = stack_series(layers, omega, order)[_SLOT[_FIELDS[side, quantity]]]
    return tuple(jnp.moveaxis(values, -1, 0))


def _check_static(stack, polarization, side, quantity, orders, method):
    if polarization not in ("s", "p", "both"):
        raise ValueError(f"polarization must be 's', 'p' or 'both' (an average has no phase), got {polarization!r}")
    if (side, quantity) not in _FIELDS:
        raise ValueError(f"side must be 'front' or 'back' and quantity 'r' or 't', got {side!r} and {quantity!r}")
    if not orders or not set(orders) <= {1, 2, 3, 4}:
        raise ValueError(f"orders must be a subset of (1, 2, 3, 4), got {orders!r}")
    if method not in ("nested", "taylor"):
        raise ValueError(f"method must be 'nested' or 'taylor', got {method!r}")
    if any(stack.incoherent):
        raise ValueError("a stack with incoherent layers has no phase; keep only the coherent coating")
    if any(isinstance(m, Gridded) for m in stack.materials):
        raise TypeError("a tabulated stack has no dispersion; pass the stack before tabulate()")


@partial(jax.jit, static_argnames=("polarization", "side", "quantity", "orders", "method"))
def dispersion_at(
    stack: Stack,
    omega,
    *,
    angles=None,
    xi=None,
    polarization="s",
    side="front",
    quantity="r",
    orders=(1, 2, 3),
    method="nested",
) -> Dispersion | PolPair:
    """Phase derivatives of ``r`` or ``t`` at the frequencies ``omega (n_omega,)`` in rad/fs. Pure.

    Arguments
    ---------
    angles, xi:
        Fixed angles in radians (in the medium of the chosen side) or fixed in-plane wavevectors, as in ``spectrum``.
    side:
        ``"back"`` lights the stack from the exit medium.
    quantity:
        ``"r"`` is referenced at the first interface, ``"t"`` runs from the first to the last interface.
    orders:
        Static subset of ``(1, 2, 3, 4)`` for GD, GDD, TOD, FOD.
    method:
        ``"nested"`` differentiates the solver; ``"taylor"`` carries truncated series through the layers, which is faster for high orders.
        Both are exact.
    """
    orders = tuple(orders)
    _check_static(stack, polarization, side, quantity, orders, method)
    if angles is not None and xi is not None:
        raise ValueError("give angles or xi, not both")
    omega = jnp.atleast_1d(jnp.asarray(omega))
    if polarization == "both":
        kw = {"angles": angles, "xi": xi, "side": side, "quantity": quantity, "orders": orders, "method": method}
        return PolPair(*(dispersion_at(stack, omega, polarization=p, **kw) for p in "sp"))
    grid = jnp.atleast_1d(jnp.asarray(xi if xi is not None else jnp.zeros(1, omega.dtype) if angles is None else angles))
    order = max(orders)

    def one(w, x):
        place = (None, x) if xi is not None else (x, None)
        args = stack, *place, polarization, side, quantity
        if method == "taylor":
            tower = _taylor_tower(w, *args, order)
        else:
            tower = derivative_tower(lambda v: amplitude(v, *args), w, order)
        return from_tower(tower)._replace(power=_power(w, *args))

    out = jax.vmap(jax.vmap(one, (None, 0)), (0, None), out_axes=1)(omega, grid)
    wanted = [getattr(out, name) if i in orders else None for i, name in ((2, "gdd"), (3, "tod"), (4, "fod"))]
    return Dispersion(omega, omega_to_wavelength(omega), out.phase, out.gd, *wanted, out.power)


def check_dispersion(stack: Stack, wavelengths, *, orders=(1, 2, 3)) -> tuple[str, ...]:
    """Messages about materials whose tables cannot give the requested derivatives, and about float32 (host side)."""
    wl = np.atleast_1d(np.asarray(wavelengths, float))
    layout, d = np.asarray(stack.layout), np.asarray(stack.thickness, float)
    messages = []
    for index in sorted(set(layout[1:-1].tolist())):
        report = check_smooth_for_derivatives(stack.materials[index], wl.min(), wl.max(), order=max(orders))
        if report.message:
            messages.append(report.message)
    middle = np.asarray([complex(nk(stack.materials[i], jnp.asarray(np.median(wl)))).real for i in layout[1:-1]])
    advice = precision_advice(float(np.sum(middle * d)), order=max(orders), dtype=stack.thickness.dtype)
    return (*messages, *(f"use jax_enable_x64: {reason}" for reason in advice))


def dispersion(
    stack: Stack,
    wavelengths=None,
    *,
    omegas=None,
    angles=None,
    xi=None,
    polarization="s",
    side="front",
    quantity="r",
    orders=(1, 2, 3),
    smoothness="warn",
    method="nested",
) -> Dispersion | PolPair:
    """:func:`dispersion_at` for wavelengths in metres, with checks (host side).

    A linear table has no curvature, so its GDD is wrong. ``smoothness`` is ``"warn"``, ``"error"`` or ``"off"``.
    """
    if (wavelengths is None) == (omegas is None):
        raise ValueError("give wavelengths or omegas, exactly one of them")
    if smoothness not in ("warn", "error", "off"):
        raise ValueError(f"smoothness must be 'warn', 'error' or 'off', got {smoothness!r}")
    omega = wavelength_to_omega(jnp.atleast_1d(jnp.asarray(wavelengths))) if omegas is None else jnp.atleast_1d(jnp.asarray(omegas))
    _check_static(stack, polarization, side, quantity, tuple(orders), method)
    wl = np.asarray(omega_to_wavelength(omega), float)
    outer = stack.materials[int(stack.layout[-1 if side == "back" else 0])]
    check_incidence(np.asarray(nk(outer, jnp.asarray(wl))), angles, xi)
    if smoothness != "off":
        messages = check_dispersion(stack, wl, orders=tuple(orders))
        if messages and smoothness == "error":
            raise ValueError("; ".join(messages))
        for message in messages:
            warnings.warn(message, UserWarning, stacklevel=2)
    return dispersion_at(
        stack,
        omega,
        angles=angles,
        xi=xi,
        polarization=polarization,
        side=side,
        quantity=quantity,
        orders=tuple(orders),
        method=method,
    )

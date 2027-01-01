"""Interface coefficients ``(r_ij, t_ij, r_ji, t_ji)``.

Contract for a custom ``interface_fn``:

- signature ``fn(n_i, n_j, q_i, q_j, k0, params, *, polarization) -> InterfaceCoeffs``;
- pure and elementwise: it broadcasts over the interface axis and any leading axis;
- ``polarization`` is the static string ``"s"`` or ``"p"``;
- ``params`` is a pytree (or ``None``) whose leaves broadcast to ``(N+1,)`` and do not depend on
  the wavelength. The function receives ``k0 = 2 pi / wavelength`` and computes any wavelength
  dependence itself;
- the dtype follows the inputs and there is no Python branching on values;
- it is a module-level function. A new ``lambda`` or ``partial`` per call is a new static value and
  recompiles; put numbers in ``params`` instead.

The kernel never assumes the Stokes relations, so ``r_ji`` may differ from ``-r_ij``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

__all__ = [
    "InterfaceCoeffs",
    "RoughParams",
    "SheetParams",
    "fresnel_coefficients",
    "rough_coefficients",
    "sheet_coefficients",
    "stack_interfaces",
]


class InterfaceCoeffs(NamedTuple):
    """Amplitude coefficients, one entry per interface: ``i`` is above, ``j`` is below."""

    r_ij: Array
    t_ij: Array
    r_ji: Array
    t_ji: Array


def fresnel_coefficients(n_i, n_j, q_i, q_j, k0, params=None, *, polarization: Literal["s", "p"]) -> InterfaceCoeffs:
    """Fresnel coefficients in q-form (no angle, no division by ``eps``), Byrnes signs."""
    if polarization == "s":
        a, b, up, down = q_i, q_j, 2 * q_i, 2 * q_j
    else:
        a, b = n_j * n_j * q_i, n_i * n_i * q_j
        up, down = 2 * n_i * n_j * q_i, 2 * n_i * n_j * q_j
    total = a + b
    r = (a - b) * (1 / total)
    return InterfaceCoeffs(r, up / total, -r, down / total)  # exactly (0, 1, 0, 1) between equal media


def stack_interfaces(
    nk: Array,
    q: Array,
    k0: Array,
    *,
    polarization: Literal["s", "p"],
    interface_fn: Callable[..., InterfaceCoeffs] = fresnel_coefficients,
    interface_params: Any = None,
) -> InterfaceCoeffs:
    """Coefficients of the ``N+1`` interfaces of a stack with media ``nk, q (..., N+2)``."""
    return interface_fn(nk[..., :-1], nk[..., 1:], q[..., :-1], q[..., 1:], k0, interface_params, polarization=polarization)


class SheetParams(NamedTuple):
    """Conducting sheets on the interfaces: ``sigma Z0``, dimensionless, ``(N+1,)``, 0 where there is none."""

    sigma_t: Array


def sheet_coefficients(n_i, n_j, q_i, q_j, k0, params: SheetParams, *, polarization: Literal["s", "p"]) -> InterfaceCoeffs:
    """Fresnel coefficients of an interface that carries a surface current ``J = sigma E`` (T. Zhan et al., J. Phys. Condens. Matter 25, 215301, 2013)."""
    s = params.sigma_t
    if polarization == "s":
        total = q_i + q_j + s
        return InterfaceCoeffs((q_i - q_j - s) / total, 2 * q_i / total, (q_j - q_i - s) / total, 2 * q_j / total)
    a, b, c = n_j * n_j * q_i, n_i * n_i * q_j, s * q_i * q_j
    total, cross = a + b + c, 2 * n_i * n_j
    return InterfaceCoeffs((a - b + c) / total, cross * q_i / total, (b - a + c) / total, cross * q_j / total)


@partial(jax.tree_util.register_dataclass, data_fields=["sigma"], meta_fields=["model", "t_factor"])
@dataclass(frozen=True, eq=False)
class RoughParams:
    """Rms roughness of the interfaces in metres, ``(N+1,)``; 0 is a smooth interface.

    ``model``: ``"nevot_croce"`` (height changes over short distances) or ``"debye_waller"`` (long distances). ``t_factor=False`` leaves the transmission
    unchanged.
    """

    sigma: Array
    model: str = "nevot_croce"
    t_factor: bool = True


def rough_coefficients(n_i, n_j, q_i, q_j, k0, params: RoughParams, *, polarization: Literal["s", "p"]) -> InterfaceCoeffs:
    """Fresnel coefficients with the loss of specular light at rough interfaces. The missing power is scattered; ``R + T + A < 1`` is right."""
    c = fresnel_coefficients(n_i, n_j, q_i, q_j, k0, polarization=polarization)
    s2 = (k0 * params.sigma) ** 2
    if params.model == "nevot_croce":
        r_ij = r_ji = jnp.exp(-2 * q_i * q_j * s2)
        t = jnp.exp((q_i - q_j) ** 2 * s2 / 2)
    elif params.model == "debye_waller":
        r_ij, r_ji, t = jnp.exp(-2 * q_i * q_i * s2), jnp.exp(-2 * q_j * q_j * s2), 1  # type: ignore[assignment]
    else:
        raise ValueError(f"model must be 'nevot_croce' or 'debye_waller', got {params.model!r}")
    t = t if params.t_factor else 1  # type: ignore[assignment]
    return InterfaceCoeffs(c.r_ij * r_ij, c.t_ij * t, c.r_ji * r_ji, c.t_ji * t)

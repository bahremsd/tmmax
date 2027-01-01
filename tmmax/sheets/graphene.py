"""Optical conductivity of graphene in the random-phase approximation (local limit).

L. A. Falkovsky, J. Phys.: Conf. Ser. 129, 012004 (2008); G. W. Hanson, J. Appl. Phys. 103, 064302 (2008), here with the time factor ``exp(-i w t)``,
so ``Re sigma >= 0`` is absorption.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import units
from ..core.interfaces import InterfaceCoeffs, SheetParams, sheet_coefficients

__all__ = [
    "GrapheneParams",
    "SIGMA_0",
    "Z0",
    "graphene_coefficients",
    "graphene_conductivity",
    "graphene_params",
    "sheet_params",
]

Z0 = 376.730313668  # ohm, impedance of free space
_HBAR_EV = units.H_PLANCK / (2 * np.pi * units.Q_ELECTRON)  # eV s
SIGMA_0 = units.Q_ELECTRON**2 * np.pi / (2 * units.H_PLANCK)  # e^2 / (4 hbar) in siemens: the universal optical value
_KB_EV = units.K_BOLTZMANN / units.Q_ELECTRON


class GrapheneParams(NamedTuple):
    """One entry per interface, ``(N+1,)``; ``nodes`` and ``weights`` belong to the frequency integral."""

    mu_c_eV: Array  # chemical potential
    tau_s: Array  # relaxation time
    temperature_K: Array
    layers: Array  # number of independent sheets, 0 = none
    nodes: Array
    weights: Array


def _softplus2(x):
    """``ln(2 cosh(x / 2))`` without overflow."""
    return jnp.abs(x) / 2 + jnp.log1p(jnp.exp(-jnp.abs(x)))


def graphene_conductivity(photon_eV, *, mu_c_eV, tau_s, temperature_K, nodes, weights) -> Array:
    """Sheet conductivity in units of ``SIGMA_0 = e^2 / (4 hbar)`` at a photon energy in eV. Pure."""
    kT = _KB_EV * jnp.asarray(temperature_K)
    E, mu = jnp.asarray(photon_eV), jnp.asarray(mu_c_eV)
    intra = (8 / np.pi) * kT * 1j / (E + 1j * _HBAR_EV / jnp.asarray(tau_s)) * _softplus2(mu / kT)

    def G(e):  # sinh(e/kT) / (cosh(mu/kT) + cosh(e/kT)) = f(-e) - f(e)
        return 0.5 * (jnp.tanh((e + mu) / (2 * kT)) + jnp.tanh((e - mu) / (2 * kT)))

    # 4i E/pi int_0^inf (G(e) - G(E/2)) / (E^2 - 4 e^2) de, written with e = E/2 (1+t)/(1-t) for t in (-1, 1)
    half = G(E / 2)
    e = E / 2 * (1 + nodes) / (1 - nodes)
    inter = half - 1j / np.pi * jnp.sum(weights * (G(e) - half) / nodes)
    return intra + inter


def _nodes(n):
    """Gauss-Legendre on (-1, 0) and (0, 1): the integrand is smooth across the middle but its values come from both sides."""
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = (x + 1) / 2, w / 2
    return np.concatenate([x - 1, x]), np.concatenate([w, w])


def graphene_params(
    n_layers: int, at: int | Sequence[int], *, mu_c_eV, tau_s=1e-13, temperature_K=300.0, sheets=1, n_quad: int = 128
) -> GrapheneParams:
    """Put graphene on the interfaces ``at`` of a stack with ``n_layers`` layers (host side).

    Interface 0 lies between the incidence medium and layer 0. The sheets of a multilayer are treated as independent. ``n_quad`` is enough for photon
    energies above about ``k_B T``.
    """
    n = n_layers + 1
    where = np.atleast_1d(np.asarray(at, int))
    if (where < 0).any() or (where >= n).any():
        raise ValueError(f"interfaces run from 0 to {n - 1}, got {where.tolist()}")
    dtype = jnp.result_type(float)
    full = lambda v: jnp.full(n, 1.0, dtype) * jnp.asarray(v, dtype)  # noqa: E731
    x, w = _nodes(n_quad)
    return GrapheneParams(
        full(mu_c_eV),
        full(tau_s),
        full(temperature_K),
        jnp.zeros(n, dtype).at[where].set(jnp.asarray(sheets, dtype)),
        jnp.asarray(x, dtype),
        jnp.asarray(w, dtype),
    )


def graphene_coefficients(n_i, n_j, q_i, q_j, k0, params: GrapheneParams, *, polarization) -> InterfaceCoeffs:
    """Interface rule for ``spectrum(..., interface_fn=graphene_coefficients, interface_params=graphene_params(...))``."""
    photon = units.HC_EV_M / (2 * np.pi) * k0
    one = lambda mu, tau, T: graphene_conductivity(  # noqa: E731
        photon, mu_c_eV=mu, tau_s=tau, temperature_K=T, nodes=params.nodes, weights=params.weights
    )
    sigma = jax.vmap(one)(params.mu_c_eV, params.tau_s, params.temperature_K)
    sigma_t = SIGMA_0 * Z0 * params.layers * sigma
    return sheet_coefficients(n_i, n_j, q_i, q_j, k0, SheetParams(sigma_t.astype(q_i.dtype)), polarization=polarization)


def sheet_params(n_layers: int, at, sigma_S) -> SheetParams:
    """Sheets of constant conductivity in siemens on the interfaces ``at`` (host side); use with ``core.sheet_coefficients``."""
    values = np.zeros(n_layers + 1, complex)
    values[np.atleast_1d(np.asarray(at, int))] = np.asarray(sigma_S) * Z0
    return SheetParams(jnp.asarray(values, jnp.result_type(float, 1j)))

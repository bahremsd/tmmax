"""Radiative heat flux between two flat bodies across a vacuum gap, from the far field down to nanometres.

    q = 1/(4 pi^2) int dw [U(w, T1) - U(w, T2)] int k dk sum_{s,p} X(w, k),   U = hbar w / (exp(hbar w / kT) - 1)

(D. Polder, M. Van Hove, Phys. Rev. B 4, 3303 (1971)). ``X`` is the probability that a wave crosses the gap. Below about one thermal wavelength evanescent
waves tunnel and the flux exceeds that of black bodies. Bodies are stacks whose first medium is the gap (vacuum).
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ... import units
from ...api import Stack
from ...core import coherent_point
from ...materials import DrudeLorentz, resolve_nk

__all__ = ["HeatFlux", "heat_transfer_coefficient", "nearfield_heat_flux", "polar_dielectric", "transmission_function"]

HBAR = units.H_PLANCK / (2 * np.pi)
C = 299792458.0


def polar_dielectric(eps_inf, w_to, w_lo, gamma) -> DrudeLorentz:
    """One phonon oscillator from frequencies in rad/s: ``eps = eps_inf (w_lo^2 - w^2 - i g w) / (w_to^2 - w^2 - i g w)``."""
    ev = HBAR / units.Q_ELECTRON
    return DrudeLorentz(eps_inf=eps_inf, amp_eV2=[eps_inf * (w_lo**2 - w_to**2) * ev**2], e0_eV=[w_to * ev], gamma_eV=[gamma * ev])


def transmission_function(r1, r2, decay_or_phase, prop) -> Array:
    """Transmission probability from the reflection amplitudes of the two bodies; ``decay_or_phase = kz gap`` (real for travelling waves)."""
    travel = (1 - jnp.abs(r1) ** 2) * (1 - jnp.abs(r2) ** 2) / jnp.abs(1 - r1 * r2 * jnp.exp(2j * jnp.where(prop, decay_or_phase, 0))) ** 2
    fall = jnp.exp(-2 * jnp.where(prop, 0, decay_or_phase))
    tunnel = 4 * jnp.imag(r1) * jnp.imag(r2) * fall / jnp.abs(1 - r1 * r2 * fall) ** 2
    return jnp.where(prop, travel, tunnel)


class HeatFlux(NamedTuple):
    """Total flux, its spectrum, and the shares of travelling and evanescent waves."""

    q: Array  # W/m^2, positive from body 1 to body 2
    spectral: Array  # (n_omega,) W/m^2 per rad/s
    propagating: Array
    evanescent: Array


def _nodes(n_prop, n_evan, cut):
    x, w = np.polynomial.legendre.leggauss(n_prop)
    angle, wa = (x + 1) * np.pi / 4, w * np.pi / 4
    y, v = np.polynomial.legendre.leggauss(n_evan)
    s, vs = (y + 1) / 2, v / 2
    return (np.sin(angle), wa * np.sin(angle) * np.cos(angle)), (cut * s**2, 2 * cut * s * vs)  # denser near the light line


@partial(jax.jit, static_argnames=("n_prop", "n_evan", "decay_cut"))
def _exchange(body1, body2, gap, omegas, n_prop, n_evan, decay_cut):
    """``(1 / 4 pi^2) int k dk X`` per frequency: ``(propagating, evanescent)``, each ``(n_omega,)``."""
    real = jnp.result_type(float)
    (u, wu), (x, wx) = _nodes(n_prop, n_evan, decay_cut)
    u, wu, x, wx = (jnp.asarray(v, real) for v in (u, wu, x, wx))
    wl = 2 * jnp.pi * C / omegas
    index = [resolve_nk(b.materials, b.layout, wl) for b in (body1, body2)]

    def one(w, l, n1, n2):
        k0 = w / C
        kappa = x / gap  # decay constant in the gap
        xi = jnp.concatenate([u, jnp.sqrt(1 + (kappa / k0) ** 2)])
        prop = jnp.arange(xi.shape[0]) < n_prop
        across = jnp.concatenate([k0 * jnp.sqrt(1 - u * u) * gap, x])
        total = 0.0
        for pol in "sp":
            r1, r2 = (jax.vmap(lambda s: coherent_point(n, b.thickness, l, s, polarization=pol).r)(xi) for n, b in ((n1, body1), (n2, body2)))
            total = total + transmission_function(r1, r2, across, prop)
        return k0**2 * jnp.sum(wu * total[:n_prop]) / (4 * jnp.pi**2), jnp.sum(wx * kappa * total[n_prop:]) / gap / (4 * jnp.pi**2)

    return jax.lax.map(lambda a: one(*a), (omegas, wl, *index))


def _energy(omega, T):
    y = HBAR * omega / (units.K_BOLTZMANN * T)
    return HBAR * omega / jnp.expm1(y)


def nearfield_heat_flux(body1: Stack, body2: Stack, gap, T1, T2, omegas, *, n_prop: int = 64, n_evan: int = 256, decay_cut: float = 20.0) -> HeatFlux:
    """Heat flux between the bodies at ``T1`` and ``T2`` (kelvin) across ``gap`` (metres).

    ``omegas`` (rad/s, rising) must cover the thermal spectrum and resolve the phonon or plasmon lines. Use double precision for small gaps.
    """
    w = jnp.asarray(omegas, jnp.result_type(float))
    prop, evan = _exchange(body1, body2, jnp.asarray(gap, w.dtype), w, n_prop, n_evan, decay_cut)
    dU = _energy(w, T1) - _energy(w, T2)
    a, b = jnp.trapezoid(dU * prop, w), jnp.trapezoid(dU * evan, w)
    return HeatFlux(a + b, dU * (prop + evan), a, b)


def heat_transfer_coefficient(body1: Stack, body2: Stack, gap, T, omegas, *, n_prop: int = 64, n_evan: int = 256, decay_cut: float = 20.0) -> Array:
    """``dq/dT`` in W/(m^2 K) for bodies near the same temperature."""
    w = jnp.asarray(omegas, jnp.result_type(float))
    prop, evan = _exchange(body1, body2, jnp.asarray(gap, w.dtype), w, n_prop, n_evan, decay_cut)
    slope = jax.jvp(lambda t: _energy(w, t), (jnp.asarray(T, w.dtype),), (jnp.ones((), w.dtype),))[1]
    return jnp.trapezoid(slope * (prop + evan), w)

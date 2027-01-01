"""Where the light of an OLED goes: air, glass, waveguide modes, evanescent waves or absorption.

The exit medium of the stack is the thick glass; its outer surface is treated incoherently. ``orientation`` is the share of horizontal dipoles, 2/3 for an
isotropic emitter. Powers are relative to the emission in an infinite medium, so the channels add up to the Purcell factor.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...api import Stack
from ...core import coherent
from .dipole import EmissionQuadrature, _spectrum, cavity, emission_quadrature, emitter_media

__all__ = ["Channels", "channel_fractions", "emission_channels", "far_field_pattern", "outcoupling_efficiency"]


class Channels(NamedTuple):
    """Emitted power per channel, relative to the emission in an infinite medium."""

    air: Array
    substrate: Array  # trapped in the glass by total reflection
    waveguide: Array  # guided in the thin layers
    evanescent: Array  # plasmons and lossy surface waves
    absorbed: Array  # absorbed on the way out, and light that leaves through the back


def _fluxes(nk, d, wl, u, layer, z, orientation):
    """Power density per ``u du`` that leaves downwards into the exit medium, for s and p; only for ``u < 1``."""
    c = cavity(nk, d, wl, u, layer, z)
    l = jnp.sqrt(jnp.maximum(c.l2, 1e-30))
    (a_s, b_s, h_s), (a_p, b_p, h_p) = c.s, c.p
    f_s, f_p = 1 / jnp.abs(1 - a_s * b_s) ** 2, 1 / jnp.abs(1 - a_p * b_p) ** 2
    s = 0.375 / l * jnp.abs(1 + a_s) ** 2 * f_s * h_s.T_down
    p_par = 0.375 * l * jnp.abs(1 - a_p) ** 2 * f_p * h_p.T_down
    p_perp = 0.75 * u**2 / l * jnp.abs(1 + a_p) ** 2 * f_p * h_p.T_down
    return orientation * s, orientation * p_par + (1 - orientation) * p_perp


def _glass_to_outside(nk, d, wl, xi, n_out, incoherent):
    """Share of the power in the glass that gets out, per polarization, with all round trips between the surface and the device."""
    grid = xi[:, None]
    out = []
    for pol in "sp":
        surface = coherent(jnp.stack([nk[-1], jnp.asarray(n_out, nk.dtype)])[None], jnp.zeros(0, d.dtype), wl[None], grid, polarization=pol)
        device = coherent(nk[None, ::-1], d[::-1], wl[None], grid, polarization=pol)
        back = device.R[:, 0] if incoherent else 0.0
        out.append(surface.T[:, 0] / (1 - surface.R[:, 0] * back))
    return out


def _breaks(nk, n_out):
    """Limits of the channels in ``u``, from concrete indices (host side)."""
    n = np.asarray(nk)
    dielectric = [x.real for x in n if x.real > x.imag]
    return n_out, float(n[-1].real), max(dielectric)


@partial(jax.jit, static_argnames=("emitter_layer", "n_segments", "incoherent_substrate"))
def _channels(stack, wavelength, z, orientation, n_out, quad, limits, emitter_layer, n_segments, incoherent_substrate):
    nk, wl = emitter_media(stack, wavelength)
    d, n_e = stack.thickness, jnp.real(nk[emitter_layer + 1])
    K = _spectrum(cavity(nk, d, wl, quad.u, emitter_layer, z), quad.u, quad.prop, quad.weight)
    total = orientation * (K.par_s + K.par_p) + (1 - orientation) * K.perp
    # u du = u |l| (du / |l|); the nodes below the light line of the glass are real
    u = jnp.where(quad.prop, quad.place, 0.5)
    s, p = _fluxes(nk, d, wl, u, emitter_layer, z, orientation)
    measure = jnp.where(quad.prop, jnp.real(quad.weight) * u * jnp.sqrt(1 - u * u), 0)
    glass_s, glass_p = s * measure, p * measure
    xi = quad.place * n_e
    out_s, out_p = _glass_to_outside(nk, d, wl, jnp.where(xi < n_out, xi, 0.0), n_out, incoherent_substrate)
    in_air, in_glass = xi < n_out, xi < limits[0]
    air = jnp.sum(jnp.where(in_air, glass_s * out_s + glass_p * out_p, 0))
    trapped = jnp.sum(jnp.where(in_glass & ~in_air, jnp.where(quad.prop, glass_s + glass_p, total), 0))
    guided = jnp.sum(jnp.where(~in_glass & (xi < limits[1]), total, 0))
    bound = jnp.sum(jnp.where(~in_glass & (xi >= limits[1]), total, 0))
    return Channels(air, trapped, guided, bound, jnp.sum(total) - air - trapped - guided - bound)


def emission_channels(
    stack: Stack,
    wavelength,
    *,
    emitter_layer: int,
    z,
    orientation=2 / 3,
    n_outside: float = 1.0,
    incoherent_substrate: bool = True,
    quadrature: EmissionQuadrature | None = None,
) -> Channels:
    """Split of the emitted power at one wavelength (host side, the result can be mapped by a loop over wavelengths).

    Channels are cut by the in-plane wavevector. Losses of waveguide and evanescent waves are not listed apart. ``absorbed`` also holds the light that is
    lost between the glass surface and the device.
    """
    nk, _ = emitter_media(stack, wavelength)
    n_e = float(np.asarray(nk)[emitter_layer + 1].real)
    n_out, n_glass, n_guide = _breaks(nk, n_outside)
    if quadrature is None:
        outer = max(n_glass, n_out, *(n for n in [float(np.asarray(nk)[0].real)] if n < n_guide))
        quadrature = emission_quadrature(breaks=[n / n_e for n in (n_out, n_glass, n_guide, outer)], detour_from=outer / n_e)
    limits = jnp.asarray([n_glass, max(n_guide, n_glass)], stack.thickness.dtype)
    return _channels(stack, wavelength, z, orientation, n_out, quadrature, limits, emitter_layer, 0, incoherent_substrate)


def channel_fractions(channels: Channels) -> Channels:
    """Every channel over the sum of all."""
    total = sum(channels)
    return Channels(*(c / total for c in channels))


@partial(jax.jit, static_argnames=("emitter_layer", "incoherent_substrate"))
def far_field_pattern(
    stack: Stack, wavelength, angles, *, emitter_layer: int, z, orientation=2 / 3, n_outside=1.0, incoherent_substrate: bool = True
) -> tuple[Array, Array]:
    """``(I_s, I_p)`` per steradian at the ``angles`` (radians, outside the glass). The integral over the hemisphere is the ``air`` channel."""
    nk, wl = emitter_media(stack, wavelength)
    theta = jnp.asarray(angles, wl.dtype)
    ratio = n_outside / jnp.real(nk[emitter_layer + 1])
    xi = n_outside * jnp.sin(theta)
    s, p = _fluxes(nk, stack.thickness, wl, ratio * jnp.sin(theta), emitter_layer, z, orientation)
    out_s, out_p = _glass_to_outside(nk, stack.thickness, wl, xi, n_outside, incoherent_substrate)
    solid = ratio**2 * jnp.cos(theta) / (2 * jnp.pi)  # u du = ratio^2 sin cos dtheta and dOmega = 2 pi sin dtheta
    return s * out_s * solid, p * out_p * solid


def outcoupling_efficiency(
    stack: Stack, wavelengths, photon_spectrum, *, emitter_layer: int, z, orientation=2 / 3, quantum_yield=1.0, channel: str = "air", **kw
) -> Array:
    """Share of the excitons that send a photon into ``channel``, averaged over the emission spectrum (photon numbers).

    ``q_eff = q F_channel / (1 - q + q F)``: a strong cavity helps a poor emitter (M. Furno et al., Phys. Rev. B 85, 115205 (2012)).
    """
    if channel not in Channels._fields:
        raise ValueError(f"channel must be one of {Channels._fields}, got {channel!r}")
    wl, weight = np.asarray(wavelengths, float), jnp.asarray(photon_spectrum)
    values = []
    for w in wl:
        c = emission_channels(stack, w, emitter_layer=emitter_layer, z=z, orientation=orientation, **kw)
        values.append(quantum_yield * getattr(c, channel) / (1 - quantum_yield + quantum_yield * sum(c)))
    return jnp.trapezoid(jnp.stack(values) * weight, wl) / jnp.trapezoid(weight, wl) if wl.size > 1 else values[0]

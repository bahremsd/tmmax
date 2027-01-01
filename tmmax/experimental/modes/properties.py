"""Group index, propagation length, confinement and field of a mode."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ...api import Stack
from ...materials import resolve_nk
from .solver import layer_matrices, outer_admittance, outer_q, refine_mode

__all__ = ["ModeProfile", "confinement_factor", "group_index", "layer_integrals", "mode_profile", "propagation_length"]


def propagation_length(neff, wavelength) -> Array:
    """Distance in metres over which the power falls to ``1/e``; infinite for a lossless mode."""
    k = jnp.imag(neff)
    return jnp.where(k > 0, wavelength / (4 * jnp.pi * jnp.where(k > 0, k, 1)), jnp.inf)


def group_index(stack: Stack, wavelength, neff, *, polarization: str = "s", sheet=(1, 1)) -> Array:
    """``n_g = n - wl dn/dwl`` of the mode next to ``neff``, with the dispersion of the materials. Use smooth materials (models or splines)."""
    wl = jnp.asarray(wavelength, jnp.result_type(float))
    n, slope = jax.jvp(lambda w: refine_mode(neff, stack, w, polarization=polarization, sheet=sheet), (wl,), (jnp.ones_like(wl),))
    return n - wl * slope


class ModeProfile(NamedTuple):
    """Tangential field ``E`` and magnetic field ``H`` (times the vacuum impedance) at the depths ``z``; ``intensity`` is ``|E|^2`` of all components."""

    z: Array
    E: Array
    H: Array
    intensity: Array
    power: Array  # flux along the guide


def _interfaces(stack, wavelength, neff, polarization, sheet):
    """Media and ``(E, H)`` at the top of every layer and at the last interface, from the top (upper half) and from the bottom (lower half)."""
    nk = resolve_nk(stack.materials, stack.layout, jnp.asarray(wavelength, jnp.result_type(float))[None])[0]
    k0 = 2 * jnp.pi / wavelength
    eps = nk * nk
    q_top, q_bottom = outer_q(eps[0], neff, sheet[0]), outer_q(eps[-1], neff, sheet[1])
    M = layer_matrices(nk, stack.thickness, k0, neff, polarization)
    bottom = jnp.stack([jnp.ones_like(q_bottom), outer_admittance(eps[-1], q_bottom, polarization)])
    top = jnp.stack([jnp.ones_like(q_top), -outer_admittance(eps[0], q_top, polarization)])

    # both directions grow towards the core, which is the stable direction; they meet where the product of their sizes is largest
    def up(v, m):
        w = m @ v
        size = jnp.max(jnp.abs(w))
        return w / size, (w / size, jnp.log(size))

    def down(v, m):
        inverse = jnp.stack([jnp.stack([m[1, 1], -m[0, 1]]), jnp.stack([-m[1, 0], m[0, 0]])])
        w = inverse @ v
        size = jnp.max(jnp.abs(w))
        return w / size, (w / size, jnp.log(size))

    scale = jnp.abs(jnp.imag(jnp.sqrt(eps[1:-1] - neff**2 + 0j)) * k0 * stack.thickness)  # the factor that layer_matrices took out
    _, (from_bottom, s_up) = lax.scan(up, bottom, M, reverse=True)
    _, (from_top, s_down) = lax.scan(down, top, M)
    from_bottom = jnp.concatenate([from_bottom, bottom[None]])
    from_top = jnp.concatenate([top[None], from_top])
    log_up = jnp.concatenate([jnp.cumsum((s_up + scale)[::-1])[::-1], jnp.zeros(1)])
    log_down = jnp.concatenate([jnp.zeros(1), jnp.cumsum(s_down + scale)])
    return eps, k0, q_top, q_bottom, from_bottom, from_top, log_up, log_down


def _states(stack, wavelength, neff, polarization, sheet):
    eps, k0, qt, qb, low, high, log_up, log_down = _interfaces(stack, wavelength, neff, polarization, sheet)
    meet = lax.stop_gradient(jnp.argmax(log_up + log_down))
    ratio = jnp.vdot(low[meet], high[meet]) / jnp.vdot(low[meet], low[meet])
    index = jnp.arange(low.shape[0])
    lower = low * ratio * jnp.exp(log_up - log_up[meet])[:, None]
    upper = high * jnp.exp(log_down - log_down[meet])[:, None]
    return eps, k0, qt, qb, jnp.where((index >= meet)[:, None], lower, upper)


def _inside(eps_j, k0, neff, state, z, polarization):
    """``(E, H)`` at the depth ``z`` below a point with the fields ``state``."""
    q = jnp.sqrt(eps_j - neff**2 + 0j)
    Y = outer_admittance(eps_j, q, polarization)
    c, s = jnp.cos(k0 * q * z), jnp.sin(k0 * q * z)
    return c * state[0] + 1j * s / Y * state[1], 1j * Y * s * state[0] + c * state[1]


def _density(E, H, eps_j, neff, polarization):
    if polarization == "s":
        return jnp.abs(E) ** 2, jnp.real(neff) * jnp.abs(E) ** 2
    return jnp.abs(E) ** 2 + jnp.abs(neff / eps_j * H) ** 2, jnp.real(neff / eps_j) * jnp.abs(H) ** 2


@partial(jax.jit, static_argnames=("polarization", "sheet", "measure", "n_quad"))
def layer_integrals(stack: Stack, wavelength, neff, *, polarization: str = "s", sheet=(1, 1), measure: str = "intensity", n_quad: int = 64) -> Array:
    """Integral of ``|E|^2`` (``"intensity"``) or of the flux along the guide (``"power"``) over every medium, ``(N+2,)``, both half-spaces included."""
    if measure not in ("intensity", "power"):
        raise ValueError(f"measure must be 'intensity' or 'power', got {measure!r}")
    pick = 0 if measure == "intensity" else 1
    eps, k0, q_top, q_bottom, states = _states(stack, wavelength, neff, polarization, sheet)
    x, w = np.polynomial.legendre.leggauss(n_quad)
    u, w = jnp.asarray((x + 1) / 2, stack.thickness.dtype), jnp.asarray(w / 2, stack.thickness.dtype)

    def layer(e, d, a, b):  # from the closer end, so that decaying waves are followed in their direction of decay
        near = _density(*_inside(e, k0, neff, a, u * d / 2, polarization), e, neff, polarization)[pick]
        far = _density(*_inside(e, k0, neff, b, -u * d / 2, polarization), e, neff, polarization)[pick]
        return jnp.sum(w * (near + far)) * d / 2

    inner = jax.vmap(layer)(eps[1:-1], stack.thickness, states[:-1], states[1:])
    outer = [
        _density(*s, e, neff, polarization)[pick] / (2 * k0 * jnp.imag(q))
        for s, e, q in ((states[0], eps[0], q_top), (states[-1], eps[-1], q_bottom))
    ]
    return jnp.concatenate([outer[0][None], inner, outer[1][None]])


def confinement_factor(stack: Stack, wavelength, neff, *, layer: int, polarization: str = "s", sheet=(1, 1), measure: str = "intensity") -> Array:
    """Share of the mode in ``layer`` (0 is the first layer, -1 the medium above, ``N`` the medium below the stack)."""
    parts = layer_integrals(stack, wavelength, neff, polarization=polarization, sheet=sheet, measure=measure)
    return parts[layer + 1] / jnp.sum(parts)


def mode_profile(stack: Stack, wavelength, neff, z, *, polarization: str = "s", sheet=(1, 1)) -> ModeProfile:
    """Field of a mode at the depths ``z`` (metres, 0 at the first interface, any sign); the largest ``|E|^2`` is 1."""
    z = jnp.asarray(z, stack.thickness.dtype)
    eps, k0, q_top, q_bottom, states = _states(stack, wavelength, neff, polarization, sheet)
    edges = jnp.concatenate([jnp.zeros(1), jnp.cumsum(stack.thickness)])
    j = jnp.clip(jnp.searchsorted(edges, z, side="right") - 1, -1, stack.n_layers)

    def at(x, j):
        layer = jnp.clip(j, 0, stack.n_layers - 1) if stack.n_layers else 0
        out = []
        if stack.n_layers:
            local, d = x - edges[layer], stack.thickness[layer]
            a = _inside(eps[layer + 1], k0, neff, states[layer], local, polarization)
            b = _inside(eps[layer + 1], k0, neff, states[layer + 1], local - d, polarization)
            out = [jnp.where(local < d / 2, p, q) for p, q in zip(a, b)]
        above, below = jnp.exp(-1j * k0 * q_top * x), jnp.exp(1j * k0 * q_bottom * (x - edges[-1]))
        fields = []
        for i in range(2):
            middle = out[i] if out else states[0][i]
            fields.append(jnp.where(j < 0, states[0][i] * above, jnp.where(j >= stack.n_layers, states[-1][i] * below, middle)))
        return *fields, *_density(*fields, eps[j + 1], neff, polarization)

    E, H, intensity, power = jax.vmap(at)(z, j)
    peak = jnp.max(intensity)
    return ModeProfile(z, E / jnp.sqrt(peak), H / jnp.sqrt(peak), intensity / peak, power / peak)

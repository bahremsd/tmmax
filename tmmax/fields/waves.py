"""One solve, then everything about the inside of the stack: the shared input of all field functions.

Coherent layers hold two waves at their nearest interfaces, ``v`` (forward, at the top) and ``b`` (backward, at the
bottom). With ``u`` the depth from the top of a layer of thickness ``d``::

    E_f(u) = v exp(i kz u)      E_b(u) = b exp(i kz (d - u))      kz = k0 q = beta + i kappa

    s:  E_y = E_f + E_b
    p:  E_x = (E_f - E_b) q / N      E_z = -(E_f + E_b) xi / N

In a partly coherent stack a coherent group is lit from above and from below by independent beams. Powers add, so
each group carries two ``Lit`` entries whose results are summed.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import solve_stack
from ..core import PolPair, normalize_polarization
from ..core.coherent import cross_term, power_flow
from ..core.incoherent import group_plan
from ..stack import Stack

__all__ = [
    "IntensityForm",
    "Lit",
    "Waves",
    "abs2",
    "absorption_form",
    "intensity_form",
    "layer_flags",
    "over_polarization",
    "solve_waves",
]


def abs2(z) -> Array:
    """``|z|^2`` with a finite gradient at 0."""
    return jnp.real(z) ** 2 + jnp.imag(z) ** 2


class Lit(NamedTuple):
    """Waves in the coherent layers for one incoming beam; zero in incoherent layers."""

    v: Array  # (..., N) forward amplitude at the top
    b: Array  # (..., N) backward amplitude at the bottom
    weight: Array  # (..., N) squared amplitude of the beam relative to the light that enters the stack


class Waves(NamedTuple):
    """Solved stack for one polarization. Leading axes ``(n_angles, n_wl)``, or ``(n_points,)`` when paired."""

    R: Array
    T: Array
    r: Array | None
    t: Array | None
    nk: Array  # (..., N+2)
    q: Array  # (..., N+2)
    xi: Array
    k0: Array
    P0: Array  # power flow of the incident wave of amplitude 1
    power_entering: Array | None  # net power through the first interface; None when only powers are known
    lit: tuple[Lit, ...]
    V: Array | None = None  # (..., N) forward power at the top of incoherent layers, else 0
    W_bot: Array | None = None  # (..., N) backward power at the bottom
    A_inc: Array | None = None  # (..., N) absorption of incoherent layers


def _scatter(values, index, n):
    """Put ``values (..., m)`` at the static positions ``index``; index ``n`` is dropped (padding)."""
    out = jnp.zeros(values.shape[:-1] + (n + 1,), values.dtype)
    return out.at[..., jnp.asarray(index.reshape(-1))].set(values)[..., :n]


def _waves(res, nk, xi, wl, pol, stack) -> Waves:
    lead = res.R.shape
    k0 = 2 * jnp.pi / wl
    n = stack.n_layers
    media = jnp.broadcast_to(nk, lead + nk.shape[-1:]).astype(jnp.result_type(nk, 1j))
    k0 = jnp.broadcast_to(k0, lead)
    if not any(stack.incoherent):
        q = res.layers.q
        P0 = power_flow(media[..., 0], q[..., 0], pol)
        entering = 1 - res.R + cross_term(res.r, media[..., 0], q[..., 0], pol)
        lit = (Lit(res.layers.v, res.layers.b, jnp.ones_like(res.R)[..., None]),)
        return Waves(res.R, res.T, res.r, res.t, media, q, xi, k0, P0, entering, lit)

    info, plan = res.info, group_plan(stack.incoherent)
    g = info.groups
    lead_q = jnp.zeros(lead + (n + 2,), g.layers.q.dtype)
    q = lead_q.at[..., jnp.asarray(plan.media.reshape(-1))].set(g.layers.q.reshape(lead + (-1,)))
    P0 = power_flow(media[..., 0], q[..., 0], pol)
    ends = jnp.asarray(plan.media[:, 0]), jnp.asarray(plan.media[:, -1])
    width = plan.layer.shape[1]

    def beam(v, b, power, end):
        flow = power_flow(media[..., end], q[..., end], pol)
        ok = flow > 0
        weight = power * P0[..., None] * jnp.where(ok, 1 / jnp.where(ok, flow, 1), 0)
        fields = v, b, jnp.broadcast_to(weight[..., None], v.shape)
        return Lit(*(_scatter(x.reshape(lead + (-1,)), plan.layer, n) for x in fields))

    lit = ()
    if width:
        # Light from below: its up-going wave is a backward wave, its down-going one a forward wave.
        lit = (
            beam(g.layers.v, g.layers.b, info.F, ends[0]),
            beam(g.layers.b_back, g.layers.v_back, info.B, ends[1]),
        )
    inc = (_scatter(x, plan.incoherent, n) for x in (info.V, info.W_bot, info.A))
    r0 = g.r[..., 0]
    entering = 1 - info.B[..., 0] * g.T_back[..., 0] - g.R[..., 0] + cross_term(r0, media[..., 0], q[..., 0], pol)
    return Waves(res.R, res.T, None, None, media, q, xi, k0, P0, entering, lit, *inc)


def solve_waves(
    stack: Stack,
    wavelengths,
    angles=None,
    *,
    xi=None,
    polarization="s",
    paired=False,
    chunk_size=None,
    n_orders=None,
) -> Waves | PolPair:
    """Solve ``stack`` and return the waves in every layer, for ``"s"``, ``"p"`` or ``"both"``."""
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    outputs = frozenset({"groups"}) if any(stack.incoherent) else frozenset({"rt", "amplitudes"})
    res, nk, x = solve_stack(
        stack,
        wl,
        angles,
        xi=xi,
        polarization=polarization,
        paired=paired,
        chunk_size=chunk_size,
        outputs=outputs,
        n_orders=n_orders,
    )
    if polarization == "both":
        return PolPair(_waves(res.s, nk, x, wl, "s", stack), _waves(res.p, nk, x, wl, "p", stack))
    return _waves(res, nk, x, wl, polarization, stack)


def over_polarization(fn, polarization: str, *, average: bool = True):
    """Run ``fn(pol, waves_of)`` for one or both polarizations.

    ``"both"`` gives a ``PolPair`` and ``"u"`` the mean of the (power-like) results of s and p.
    """
    pol = normalize_polarization(polarization)
    if pol in ("s", "p"):
        return fn(pol)
    if pol == "u" and not average:
        raise ValueError("polarization='u' has no meaning here; use 's', 'p' or 'both'")
    pair = PolPair(fn("s"), fn("p"))
    if pol == "both":
        return pair
    return jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b) if jnp.issubdtype(a.dtype, jnp.inexact) else a, pair.s, pair.p)


def _pol_factors(q, n, xi, pol):
    if pol == "s":
        return jnp.ones_like(jnp.real(q)), jnp.ones_like(jnp.real(q))
    q2, x2, n2 = abs2(q), abs2(xi), abs2(n)
    return (q2 + x2) / n2, (x2 - q2) / n2


class IntensityForm(NamedTuple):
    """``|E|^2(u) = f exp(-kappa2 u) + g exp(-kappa2 (d-u)) + Re(c exp(i beta2 (u - d/2)))`` per layer."""

    forward: Array
    backward: Array
    cross: Array
    kappa2: Array
    beta2: Array


def intensity_form(w: Waves, thickness, pol) -> IntensityForm:
    """Quadratic form of ``|E|^2`` in every layer ``(..., N)``, relative to the incident ``|E0|^2``.

    Incoherent layers hold the fringe-averaged intensity of their two power beams.
    """
    d = jnp.asarray(thickness)
    q, n = w.q[..., 1:-1], w.nk[..., 1:-1]
    k0 = w.k0[..., None]
    cF, cX = _pol_factors(q, n, w.xi[..., None], pol)
    kappa2, beta2 = 2 * k0 * jnp.imag(q), 2 * k0 * jnp.real(q)
    zero = jnp.zeros_like(kappa2)
    forward, backward, cross = zero, zero, zero + 0j
    fade = jnp.exp(-kappa2 * d / 2)
    for lit in w.lit:
        forward = forward + lit.weight * cF * abs2(lit.v)
        backward = backward + lit.weight * cF * abs2(lit.b)
        cross = cross + 2 * lit.weight * cX * fade * lit.v * jnp.conj(lit.b)
    if w.V is not None:
        flow = power_flow(n, q, pol)
        per_power = cF * w.P0[..., None] * jnp.where(flow > 0, 1 / jnp.where(flow > 0, flow, 1), 0)
        forward, backward = forward + per_power * w.V, backward + per_power * w.W_bot
    return IntensityForm(forward, backward, cross, kappa2, beta2)


def absorption_form(w: Waves, thickness, pol) -> IntensityForm:
    """The same form for the absorbed power per depth ``a(u)`` in 1/m, relative to the incident power."""
    form = intensity_form(w, thickness, pol)
    n = w.nk[..., 1:-1]
    P0 = w.P0[..., None]
    scale = w.k0[..., None] * jnp.imag(n * n) * jnp.where(P0 > 0, 1 / jnp.where(P0 > 0, P0, 1), 0)
    return form._replace(forward=form.forward * scale, backward=form.backward * scale, cross=form.cross * scale)


def layer_flags(stack: Stack) -> np.ndarray:
    """Static bool per layer: is it incoherent?"""
    return np.array(stack.incoherent or (False,) * stack.n_layers, bool)

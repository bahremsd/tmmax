"""Partly coherent stacks: coherent groups joined by intensities (powers).

Every piece of the stack is a black box with four real numbers ``(R, T, Rb, Tb)``, reflectance and
transmittance for light from the front and from the back. A coherent group gets them from the coherent
kernel, an incoherent layer is ``(0, P, 0, P)`` with ``P = exp(-2 k0 d Im q)``, and the star product joins
two boxes. Nothing is ever divided by ``P``, so opaque layers cannot overflow.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ..incoherent import coherency_structure
from .batch import map_points
from .coherent import _solve_pol, cross_term
from .interfaces import fresnel_coefficients
from .kz import normal_q
from .smatrix import check_combine
from .types import CoreResult, PolPair, average_polarization, normalize_polarization

__all__ = [
    "INCOHERENT_OUTPUTS",
    "IncoherentIntensities",
    "IntensityElement",
    "GroupPlan",
    "geom_sum",
    "forward_rays",
    "group_plan",
    "incoherent",
    "incoherent_point",
    "pass_element",
    "star_intensity",
]

INCOHERENT_OUTPUTS = frozenset({"rt", "back", "intensities", "groups"})


class IntensityElement(NamedTuple):
    """Power reflectance and transmittance from the front (``R, T``) and from the back (``Rb, Tb``)."""

    R: Array
    T: Array
    Rb: Array
    Tb: Array


class IncoherentIntensities(NamedTuple):
    """Powers inside the stack per unit incident power; ``K`` incoherent layers, ``K + 1`` groups."""

    V: Array  # (..., K) forward power at the TOP of each incoherent layer
    W: Array  # (..., K) backward power at the TOP
    W_bot: Array  # (..., K) backward power at the BOTTOM
    P: Array  # (..., K) power that survives one pass
    A: Array  # (..., K) power absorbed in each incoherent layer
    F: Array  # (..., K+1) power arriving at each coherent group from above
    B: Array  # (..., K+1) power arriving at each coherent group from below
    groups: Any = None  # CoreResult of the padded groups, group axis first (only with "groups")
    loop: Array | None = None  # (..., K) round-trip factor; 1 or more is above the laser threshold


class GroupPlan(NamedTuple):
    """Static gather plan of the padded groups (NumPy arrays, built at trace time)."""

    media: np.ndarray  # (K+1, L+2) medium index of every padded slot
    layer: np.ndarray  # (K+1, L) layer index of every padded slot; N marks a zero-thickness pad
    incoherent: np.ndarray  # (K,) layer index of every incoherent layer


def group_plan(flags) -> GroupPlan:
    """Pad every group with zero-thickness layers of its exit-side medium, which is an exact no-op."""
    flags = tuple(bool(f) for f in flags)
    n = len(flags)
    inc = coherency_structure(flags).incoh_idx_fwd
    pairs = list(zip(inc[:-1], inc[1:]))
    width = max(b - a - 1 for a, b in pairs)
    media = np.array([[*range(a, b), *([b] * (width + 2 - (b - a)))] for a, b in pairs])
    layer = np.array([[*range(a, b - 1), *([n] * (width - (b - a - 1)))] for a, b in pairs], dtype=int)
    return GroupPlan(media, layer.reshape(len(pairs), width), np.array(inc[1:-1], dtype=int) - 1)


def forward_rays(q: Array, layers: np.ndarray) -> Array:
    """Use the root whose power flows downwards in the incoherent ``layers``: it grows in a gain medium.

    A coherent layer gives the same answer with either root of ``q``, a ray does not.
    """
    thick = np.zeros(q.shape[-1], bool)
    thick[layers + 1] = True
    return jnp.where(thick & (jnp.real(q) < 0), -q, q)


def geom_sum(x: Array, n_orders: int | None) -> Array:
    """``1 + x + ... `` to ``n_orders`` terms; the full series ``1/(1-x)`` for ``None``.

    Between two lossless total reflectors ``x = 1`` and no power gets in; the sum is then set to 0 so that
    values and gradients stay finite.
    """
    if n_orders is None:
        den = 1 - x
        ok = den > 0
        return jnp.where(ok, 1 / jnp.where(ok, den, 1), 0)
    total = jnp.ones_like(x)
    for _ in range(n_orders - 1):
        total = 1 + x * total
    return total


def star_intensity(a: IntensityElement, b: IntensityElement, *, n_orders: int | None = None) -> IntensityElement:
    """Element of ``a`` directly on top of ``b``."""
    s = geom_sum(a.Rb * b.R, n_orders)
    return IntensityElement(a.R + a.T * a.Tb * b.R * s, a.T * b.T * s, b.Rb + b.T * b.Tb * a.Rb * s, a.Tb * b.Tb * s)


def pass_element(P: Array) -> IntensityElement:
    """An incoherent layer that transmits the power fraction ``P`` in one pass."""
    zero = jnp.zeros_like(P)
    return IntensityElement(zero, P, zero, P)


def _then_pass(a: IntensityElement, P: Array) -> IntensityElement:
    return IntensityElement(a.R, a.T * P, a.Rb * P * P, a.Tb * P)


def _solve(nk, q, k0, thickness, plan, pol, outputs, interface_fn, interface_params, remat, n_orders, combine) -> CoreResult:
    padded = jnp.concatenate([thickness, jnp.zeros_like(thickness[:1])]) if plan.layer.size else thickness
    wanted = frozenset({"rt", "back"})
    if "groups" in outputs:
        wanted |= {"amplitudes", "amplitudes_back"}

    def group(media, layer):
        nk_g, q_g = nk[media], q[media]
        e = jnp.exp(1j * (k0 * padded[layer]) * q_g[1:-1])
        return _solve_pol(nk_g, q_g, k0, e, pol, wanted, interface_fn, interface_params, remat, combine)

    groups = jax.vmap(group)(jnp.asarray(plan.media), jnp.asarray(plan.layer))
    elements = IntensityElement(groups.R, groups.T, groups.R_back, groups.T_back)
    optical_loss = 2 * k0 * thickness[plan.incoherent] * jnp.imag(q)[plan.incoherent + 1]
    P = jnp.exp(-optical_loss)

    first = jax.tree_util.tree_map(lambda x: x[0], elements)
    rest = jax.tree_util.tree_map(lambda x: x[1:], elements)
    if n_orders is not None:
        if plan.incoherent.size != 1:
            raise ValueError("n_orders needs exactly one incoherent layer")
        total = star_intensity(_then_pass(first, P[0]), jax.tree_util.tree_map(lambda x: x[0], rest), n_orders=n_orders)
        above = first
    else:
        total, above = lax.scan(lambda a, x: (star_intensity(_then_pass(a, x[0]), x[1]), a), first, (P, rest))
    fields = {"r": None, "t": None, "R": total.R, "T": total.T}
    if "back" in outputs:
        fields.update(R_back=total.Rb, T_back=total.Tb)
    if "intensities" in outputs or "groups" in outputs:
        if n_orders is None:

            def up(below, x):  # below: element of everything under the bottom of this incoherent layer
                P_i, above_element = x
                return star_intensity(above_element, _shift(below, P_i)), below.R

            last = jax.tree_util.tree_map(lambda x: x[-1], elements)
            head = jax.tree_util.tree_map(lambda x: x[:-1], elements)
            _, R_below = lax.scan(up, last, (P, head), reverse=True)
        else:
            R_below, above = rest.R, jax.tree_util.tree_map(lambda x: x[None], first)
        V = above.T * geom_sum(above.Rb * P * P * R_below, n_orders)
        W_bot = R_below * P * V
        W = W_bot * P
        # Absorption without cancellation: forward plus backward loss, corrected for the interference of the
        # two waves at the top and the bottom interface of an absorbing layer (exact energy balance).
        n_inc, q_inc = nk[plan.incoherent + 1], q[plan.incoherent + 1]
        absorbed = (V + W_bot) * -jnp.expm1(-optical_loss)
        absorbed -= W * cross_term(groups.r_back[:-1], n_inc, q_inc, pol)
        absorbed -= V * P * cross_term(groups.r[1:], n_inc, q_inc, pol)
        one, none = jnp.ones_like(total.R)[None], jnp.zeros_like(total.R)[None]
        fields["info"] = IncoherentIntensities(  # type: ignore[assignment]
            V,
            W,
            W_bot,
            P,
            absorbed,
            jnp.concatenate([one, V * P]),
            jnp.concatenate([W, none]),
            groups if "groups" in outputs else None,
            above.Rb * P * P * R_below,
        )
    return CoreResult(**fields)  # type: ignore[arg-type]


def _shift(b: IntensityElement, P: Array) -> IntensityElement:
    """``pass_element(P)`` on top of ``b``."""
    return IntensityElement(b.R * P * P, b.T * P, b.Rb, b.Tb * P)


def incoherent_point(
    nk,
    thickness,
    wavelength,
    xi,
    *,
    incoherent,
    q0=None,
    interface_params=None,
    polarization="s",
    outputs=frozenset({"rt"}),
    interface_fn=fresnel_coefficients,
    remat=False,
    n_orders=None,
    combine="scan",
) -> CoreResult | PolPair:
    """Solve one point of a stack with coherent groups and incoherent layers.

    Same arguments as ``coherent_point``, plus the static ``incoherent`` tuple (one bool per layer, True =
    incoherent) and ``n_orders``, which keeps only the first reflection orders in a single incoherent layer.
    ``outputs`` may hold ``"back"``, ``"intensities"`` and ``"groups"``; the last two fill ``info`` with
    ``IncoherentIntensities``. There are no complex amplitudes: ``r = t = None``.
    """
    pol = normalize_polarization(polarization)
    check_combine(combine)
    unknown = frozenset(outputs) - INCOHERENT_OUTPUTS
    if unknown:
        raise ValueError(f"outputs {sorted(unknown)} do not exist for partly coherent stacks")
    if n_orders is not None and (not isinstance(n_orders, int) or n_orders < 1):
        raise ValueError(f"n_orders must be None or an integer >= 1, got {n_orders!r}")
    if interface_params is not None:
        raise NotImplementedError("interface_params are not supported in partly coherent stacks yet")
    if pol == "u" and outputs & {"intensities", "groups"}:
        raise ValueError("polarization='u' returns powers only; ask for 's', 'p' or 'both'")
    dtype = jnp.result_type(nk, thickness, wavelength, xi, 1j)
    nk, thickness = jnp.asarray(nk, dtype), jnp.asarray(thickness)
    k0 = 2 * jnp.pi / jnp.asarray(wavelength)
    plan = group_plan(incoherent)
    q = forward_rays(normal_q(nk, jnp.asarray(xi), q0=q0).astype(dtype), plan.incoherent)

    def solve(p):
        return _solve(nk, q, k0, thickness, plan, p, outputs, interface_fn, interface_params, remat, n_orders, combine)

    if pol in ("s", "p"):
        return solve(pol)
    pair = PolPair(solve("s"), solve("p"))
    return pair if pol == "both" else average_polarization(pair)


def incoherent(nk, thickness, wavelength, xi, *, q0=None, interface_params=None, chunk_size=None, paired=False, **static):
    """Grid (or paired) version of :func:`incoherent_point`; layouts as in ``coherent``."""

    def solve(nk_, wl_, xi_, q0_, d_):
        return incoherent_point(nk_, d_, wl_, xi_, q0=q0_, interface_params=interface_params, **static)

    return map_points(solve, nk, wavelength, xi, q0, thickness, chunk_size=chunk_size, paired=paired)

"""The one coherent kernel: complex amplitudes and powers of a planar stack.

A single reverse ``lax.scan`` runs from the substrate to the top and carries four complex numbers,
``(r, t, r_back, t_back)`` of the part below. It only multiplies by ``exp(i k0 q d)`` with
``Im q >= 0``, so thick absorbers and evanescent layers underflow to zero instead of overflowing.
An optional forward scan adds the wave amplitudes inside every layer.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.typing import ArrayLike

from .batch import map_points
from .diagnostics import point_diagnostics
from .interfaces import InterfaceCoeffs, fresnel_coefficients, stack_interfaces
from .kz import normal_q
from .smatrix import check_combine, propagate, star, tree_product
from .types import (
    CoreResult,
    LayerAmplitudes,
    PolPair,
    average_polarization,
    check_outputs,
    normalize_polarization,
)

__all__ = ["STATIC_ARGNAMES", "coherent", "coherent_point", "cross_term", "power_flow", "reverse_stack"]

#: Arguments of :func:`coherent` that must be static under ``jax.jit``.
STATIC_ARGNAMES = ("polarization", "outputs", "interface_fn", "remat", "return_info", "chunk_size", "paired", "combine")

RT = frozenset({"rt"})


def _abs2(z):
    return jnp.real(z) ** 2 + jnp.imag(z) ** 2


def power_flow(n: Array, q: Array, polarization: str) -> Array:
    """Normal power flow of a unit-amplitude forward wave, in units where vacuum at 0 deg gives 1.

    ``Re q`` for s and ``Re(n^2 conj(q)) / |n|^2`` for p (Byrnes amplitude convention).
    """
    if polarization == "s":
        return jnp.real(q)
    return jnp.real(n * n * jnp.conj(q)) / _abs2(n)


def cross_term(r: Array, n: Array, q: Array, polarization: str) -> Array:
    """Net flow of ``incident + r * reflected`` in a medium, minus ``1 - |r|^2``. Zero in a lossless medium.

    In an absorbing medium the two waves do not carry power independently. ``1 - |r|^2 + cross_term`` is the
    exact net power entering the interface (Byrnes' ``power_entering``).
    """
    if polarization == "s":
        return 2 * jnp.imag(r) * _ratio(jnp.imag(q), jnp.real(q))
    flow = n * n * jnp.conj(q) / _abs2(n)
    return -2 * jnp.imag(r) * _ratio(jnp.imag(flow), jnp.real(flow))


def _ratio(a, b):
    """``a / b`` with 0 where ``b <= 0`` (evanescent incidence) and a finite gradient."""
    ok = b > 0
    return jnp.where(ok, a / jnp.where(ok, b, 1), 0)


def reverse_stack(nk: Array, thickness: Array) -> tuple[Array, Array]:
    """Flip the layer axis: the same stack seen from the exit side (same ``xi``)."""
    return nk[..., ::-1], thickness[..., ::-1]


def _backward_scan(c: InterfaceCoeffs, e: Array, *, remat: bool, keep_gamma: bool):
    """Substrate-to-top recursion. Returns the total block and ``gamma (N+1,)`` or ``None``."""

    def step(below, x):
        r, t, rp, tp, e_layer = x
        total = star((r, t, rp, tp), propagate(below, e_layer))
        return total, (total[0] if keep_gamma else None)

    if remat:
        step = jax.checkpoint(step)
    init = tuple(x[-1] for x in c)
    total, gamma = lax.scan(step, init, (*(x[:-1] for x in c), e), reverse=True)
    if keep_gamma:
        gamma = jnp.concatenate([gamma, c.r_ij[-1:]])
    return total, gamma


def _tree(c: InterfaceCoeffs, e: Array):
    """The same total block by pairs of neighbours; each interface takes the layer below it along."""
    e = jnp.concatenate([e, jnp.ones_like(c.t_ij[:1])])
    return tree_product((c.r_ij, c.t_ij * e, c.r_ji * e * e, c.t_ji * e))


def _forward_scan(c: InterfaceCoeffs, e: Array, gamma: Array):
    """Top-to-substrate sweep: ``v`` at the top and ``b`` at the bottom of every layer."""

    def step(f, x):
        t, rp, e_layer, g = x  # interface j and the layer j+1 below it
        v = t * f / (1 - rp * e_layer * e_layer * g)
        down = v * e_layer
        return down, (v, g * down)

    _, (v, b) = lax.scan(step, jnp.ones_like(c.t_ij[0]), (c.t_ij[:-1], c.r_ji[:-1], e, gamma[1:]))
    return v, b


def _flip(c: InterfaceCoeffs) -> InterfaceCoeffs:
    return InterfaceCoeffs(c.r_ji[::-1], c.t_ji[::-1], c.r_ij[::-1], c.t_ij[::-1])


def _solve_pol(nk, q, k0, e, pol, outputs, interface_fn, interface_params, remat, combine="scan") -> CoreResult:
    c = stack_interfaces(nk, q, k0, polarization=pol, interface_fn=interface_fn, interface_params=interface_params)
    forward = "amplitudes" in outputs
    keep_gamma = forward or "gamma" in outputs
    if combine == "associative":
        if layer_outputs := outputs - {"rt", "back"}:
            raise ValueError(f"combine='associative' gives no numbers of single layers; outputs {sorted(layer_outputs)} need combine='scan'")
        gamma: Any = None
        r, t, r_back, t_back = _tree(c, e)
    else:
        (r, t, r_back, t_back), gamma = _backward_scan(c, e, remat=remat, keep_gamma=keep_gamma)

    top = power_flow(nk[0], q[0], pol)
    bottom = power_flow(nk[-1], q[-1], pol)
    fields = {"r": None, "t": None, "R": _abs2(r), "T": _abs2(t) * _ratio(bottom, top)}
    if "rt" in outputs:
        fields.update(r=r, t=t)
    if "back" in outputs:
        fields.update(r_back=r_back, t_back=t_back, R_back=_abs2(r_back), T_back=_abs2(t_back) * _ratio(top, bottom))
    layers = {}
    if keep_gamma:
        layers["gamma"] = gamma if "gamma" in outputs else None
    if forward:
        layers["v"], layers["b"] = _forward_scan(c, e, gamma)
    if "amplitudes_back" in outputs:
        flipped, e_flipped = _flip(c), e[::-1]
        _, gamma_back = _backward_scan(flipped, e_flipped, remat=remat, keep_gamma=True)
        v_back, b_back = _forward_scan(flipped, e_flipped, gamma_back)
        layers["v_back"], layers["b_back"] = v_back[::-1], b_back[::-1]
    if layers:
        fields["layers"] = LayerAmplitudes(q=q, **layers)
    return CoreResult(**fields)


def coherent_point(
    nk: ArrayLike,
    thickness: ArrayLike,
    wavelength: ArrayLike,
    xi: ArrayLike,
    *,
    q0: ArrayLike | None = None,
    interface_params: Any = None,
    polarization: str = "s",
    outputs: frozenset[str] = RT,
    interface_fn=fresnel_coefficients,
    remat: bool = False,
    return_info: bool = False,
    combine: str = "scan",
) -> CoreResult | PolPair:
    """Solve one ``(wavelength, xi)`` point of an all-coherent stack.

    Arguments
    ---------
    nk:
        ``(N+2,)`` complex (or real) refractive indices ``n + i k``, incidence medium first.
    thickness:
        ``(N,)`` layer thicknesses in the unit of ``wavelength`` (metres in the public API); 0 is allowed.
    wavelength:
        Vacuum wavelength, scalar.
    xi:
        In-plane wavevector ``n0 sin(theta0)``, scalar, complex allowed.
    q0:
        Optional ``n0 cos(theta0)``; keeps full precision near grazing incidence.
    interface_params:
        Traced parameters of ``interface_fn``.
    polarization:
        Static. ``"s"`` or ``"p"`` gives a ``CoreResult``; ``"both"`` a ``PolPair``; ``"u"`` averages the
        powers of s and p and has no complex amplitudes.
    outputs:
        Static frozenset out of ``OUTPUT_NAMES``; fields that are not requested are ``None``.
    interface_fn:
        Static; see ``tmmax.core.interfaces`` for the contract.
    remat:
        Static; recompute the scan steps in the backward pass (less memory, more time).
    return_info:
        Static; fill ``info`` with :class:`~tmmax.core.diagnostics.Diagnostics`.
    combine:
        Static; ``"scan"`` joins one layer after the other, ``"associative"`` neighbours in pairs: for very deep stacks on a GPU.
        Only for the outputs ``"rt"`` and ``"back"``.

    The result never contains NaN for passive media and real ``xi``. Evanescent incidence
    (``xi > n0``) has ``T = 0`` by convention and only ``r`` is meaningful there.
    """
    pol = normalize_polarization(polarization)
    check_outputs(outputs)
    check_combine(combine)
    if pol == "u" and outputs - {"rt", "back"}:
        raise ValueError("polarization='u' averages powers only; ask for 's', 'p' or 'both' to get layer amplitudes")
    dtype = jnp.result_type(nk, thickness, wavelength, xi, 1j)
    nk = jnp.asarray(nk, dtype)
    k0 = 2 * jnp.pi / jnp.asarray(wavelength)
    q = normal_q(nk, jnp.asarray(xi), q0=q0).astype(dtype)
    e = jnp.exp(1j * (k0 * jnp.asarray(thickness)) * q[1:-1])

    def solve(p):
        res = _solve_pol(nk, q, k0, e, p, outputs, interface_fn, interface_params, remat, combine)
        if return_info:
            res = res._replace(info=point_diagnostics(nk, q, jnp.asarray(xi), k0, jnp.asarray(thickness), res.R, res.T))
        return res

    if pol in ("s", "p"):
        return solve(pol)
    pair = PolPair(solve("s"), solve("p"))
    return pair if pol == "both" else average_polarization(pair)


def coherent(
    nk: Array,
    thickness: Array,
    wavelength: Array,
    xi: Array,
    *,
    q0: Array | None = None,
    interface_params: Any = None,
    chunk_size: int | None = None,
    paired: bool = False,
    **static,
) -> CoreResult | PolPair:
    """Solve an all-coherent stack on a grid of angles and wavelengths.

    ``nk`` is ``(n_wl, N+2)``, ``thickness`` ``(N,)``, ``wavelength`` ``(n_wl,)`` and ``xi`` (and ``q0``)
    ``(n_angles, n_wl)``. Leaves of the result have the leading axes ``(n_angles, n_wl)``. With
    ``paired=True`` every point is one ``(wavelength_i, xi_i)`` pair: ``xi`` is ``(n_wl,)`` and the
    leaves lead with ``(n_wl,)``. ``chunk_size`` bounds the memory (see ``tmmax.core.batch``).

    The remaining keywords are the static ones of :func:`coherent_point`. Extra batch axes come from
    ``jax.vmap``. Under ``jax.jit`` pass ``static_argnames=STATIC_ARGNAMES``.
    """

    def solve(nk_, wl_, xi_, q0_, d_, params_):
        return coherent_point(nk_, d_, wl_, xi_, q0=q0_, interface_params=params_, **static)

    return map_points(solve, nk, wavelength, xi, q0, thickness, interface_params, chunk_size=chunk_size, paired=paired)

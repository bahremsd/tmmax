"""Plane waves of the first and the last medium.

The columns of ``W`` are ``Psi`` vectors with ``E . E = 1`` in the order (forward 1, forward 2, backward 1, backward 2); for an isotropic medium that is
``s+, p+, s-, p-``. Forward means that the wave carries energy into the stack direction ``+z`` or decays along it.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ...core.kz import normal_q
from .berreman import delta_matrix
from .tensors import uniaxial_eps

__all__ = [
    "AnisotropicHalfSpace",
    "HalfSpaceModes",
    "IsotropicHalfSpace",
    "field_from_q",
    "general_halfspace",
    "halfspace_modes",
    "isotropic_halfspace",
    "mode_flux",
    "transmittance_total",
    "uniaxial_halfspace",
    "uniaxial_modes",
]


class IsotropicHalfSpace(NamedTuple):
    """A half-space with the complex index ``n``."""

    n: Array


class AnisotropicHalfSpace(NamedTuple):
    """``eps (3, 3)`` in the laboratory frame. Give ``eps_o`` and ``eps_e`` too for a uniaxial crystal: this path also works when the optic axis lies along
    the ray, where the two waves are equal."""

    eps: Array
    eps_o: Array | None = None
    eps_e: Array | None = None


class HalfSpaceModes(NamedTuple):
    """The four plane waves of a medium: (forward 1, forward 2, backward 1, backward 2)."""

    W: Array  # (4, 4)
    q: Array  # (4,) normal wavevector over k0
    Sz: Array  # (4,) power flow along +z of every unit wave
    flags: Array  # (3,) bool: two equal modes, sorting unsafe because of gain, not two forward modes


def mode_flux(psi) -> Array:
    """``Re(E_x H_y* - E_y H_x*)`` of the columns of ``psi (..., 4, m)``: 1 for a unit wave in vacuum along ``z``."""
    return jnp.real(psi[..., 0, :] * jnp.conj(psi[..., 1, :]) + psi[..., 2, :] * jnp.conj(psi[..., 3, :]))


def isotropic_halfspace(n, xi) -> HalfSpaceModes:
    n = jnp.asarray(n) + 0j
    q = normal_q(jnp.stack([n, n]), xi)[0]
    zero, one = jnp.zeros_like(q), jnp.ones_like(q)
    W = jnp.array([[zero, q / n, zero, -q / n], [zero, n, zero, n], [one, zero, one, zero], [q, zero, -q, zero]])
    return HalfSpaceModes(W, jnp.stack([q, q, -q, -q]), mode_flux(W), jnp.zeros(3, bool))


def _unit(E):
    """Scale so that ``E . E = 1`` (without conjugation, as for isotropic media)."""
    return E / jnp.sqrt(jnp.sum(E * E, -1, keepdims=True) + 0j)


def _psi(E, xi, q):
    # H = k x E with k = (xi, 0, q)
    Hx, Hy = -q * E[..., 1], q * E[..., 0] - xi * E[..., 2]
    psi = jnp.stack([E[..., 0], Hy, E[..., 1], -Hx], -1)
    # signs as in the isotropic columns: E_y > 0 for s-like waves, H_y > 0 for p-like ones
    s_like = jnp.abs(E[..., 1]) ** 2 > jnp.abs(E[..., 0]) ** 2 + jnp.abs(E[..., 2]) ** 2
    lead = jnp.where(s_like, psi[..., 2], psi[..., 1])
    return psi * jnp.where(jnp.real(lead) < 0, -1, 1)[..., None]


def field_from_q(eps, xi, q) -> Array:
    """Electric field ``(3,)`` of the plane wave ``(xi, 0, q)``: the null vector of ``k k - k^2 + eps`` from the largest cross product of its rows."""
    k = jnp.stack([xi + 0j, 0j * xi, q + 0j])
    M = k[:, None] * k[None, :] - jnp.sum(k * k) * jnp.eye(3) + eps
    cross = jnp.stack([jnp.cross(M[0], M[1]), jnp.cross(M[1], M[2]), jnp.cross(M[2], M[0])])
    size = jnp.sum(jnp.abs(cross) ** 2, -1)
    best = cross[jnp.argmax(jax.lax.stop_gradient(size))]
    return _unit(best)


def _finish(q, W, gain, degenerate) -> HalfSpaceModes:
    """Sort four waves into (forward, forward, backward, backward), s-like first."""
    Sz = mode_flux(W)
    tol = 1e3 * jnp.finfo(Sz.dtype).eps * (jnp.abs(q) + 1)
    forward = jnp.where(jnp.abs(jnp.imag(q)) > tol, jnp.imag(q) > 0, Sz > 0)
    forward = jnp.where(gain, Sz > 0, forward)
    s_part = jnp.abs(W[2]) ** 2 / (jnp.abs(W[0]) ** 2 + jnp.abs(W[2]) ** 2)
    order = jnp.argsort(jnp.where(forward, 0.0, 4.0) - jax.lax.stop_gradient(s_part))
    flags = jnp.stack([jnp.asarray(degenerate), jnp.asarray(gain), jnp.sum(forward) != 2])
    return HalfSpaceModes(W[:, order], q[order], Sz[order], flags)


def uniaxial_modes(eps, eps_o, eps_e, xi) -> HalfSpaceModes:
    """Closed form for a uniaxial crystal with any direction of the optic axis."""
    eps, eps_o, eps_e = jnp.asarray(eps) + 0j, jnp.asarray(eps_o) + 0j, jnp.asarray(eps_e) + 0j
    q_o = normal_q(jnp.sqrt(jnp.stack([eps_o, eps_o])), xi)[0]
    # extraordinary: k eps k = eps_o eps_e, a quadratic equation in q
    a, b, c = eps[2, 2], xi * (eps[0, 2] + eps[2, 0]), xi * xi * eps[0, 0] - eps_o * eps_e
    root = jnp.sqrt(b * b - 4 * a * c)
    q_e = jnp.stack([(-b + root) / (2 * a), (-b - root) / (2 * a)])
    # the axis as a dyad: a a = (eps - eps_o) / (eps_e - eps_o); its longest column is the axis
    split = eps_e - eps_o
    same = jnp.abs(split) < 1e2 * jnp.finfo(split.real.dtype).eps * jnp.abs(eps_o)
    dyad = jnp.where(same, jnp.diag(jnp.array([0, 0, 1])), (eps - eps_o * jnp.eye(3)) / jnp.where(same, 1, split))
    axis = dyad[:, jnp.argmax(jnp.abs(jnp.diagonal(jax.lax.stop_gradient(dyad))))]

    def pair(qo, qe):
        k = lambda q: jnp.stack([xi + 0j, 0j * xi, q])
        o = jnp.cross(k(qo), axis)
        small = jnp.sum(jnp.abs(o) ** 2) < 1e4 * jnp.finfo(split.real.dtype).eps * jnp.abs(eps_o) * jnp.sum(jnp.abs(axis) ** 2)
        o = jnp.where(small, jnp.array([0, 1, 0]), o)
        n_o = jnp.sqrt(eps_o)
        plain = jnp.stack([qo / n_o, 0j * qo, -xi / n_o])
        safe = jnp.where(small, eps + jnp.diag(jnp.array([0.0, 1.0, 0.0])), eps)
        e = jnp.where(small, plain, field_from_q(safe, xi, qe))
        return _unit(o), e, small

    o1, e1, d1 = pair(q_o, q_e[0])
    o2, e2, d2 = pair(-q_o, q_e[1])
    E, q = jnp.stack([o1, e1, o2, e2]), jnp.stack([q_o, q_e[0], -q_o, q_e[1]])
    gain = jnp.minimum(jnp.imag(eps_o), jnp.imag(eps_e)) < -1e2 * jnp.finfo(split.real.dtype).eps * jnp.abs(eps_o)
    return _finish(q, jax.vmap(_psi, (0, None, 0))(E, xi, q).T, gain, d1 | d2)


def uniaxial_halfspace(n_o, n_e, *, theta=0.0, phi=0.0, xi=0.0) -> HalfSpaceModes:
    """Waves of a uniaxial crystal from its two indices and the direction of its axis."""
    return uniaxial_modes(uniaxial_eps(n_o, n_e, theta=theta, phi=phi), jnp.asarray(n_o) ** 2, jnp.asarray(n_e) ** 2, xi)


def _eigenvalues(M) -> Array:
    """Eigenvalues ``(4,)`` of a 4x4 matrix as roots of its characteristic polynomial. Runs on every device, unlike ``jnp.linalg.eigvals``.

    Faddeev-LeVerrier for the coefficients and the iteration of Durand and Kerner for the roots. The last Newton step carries the derivative.
    """
    eye, c, N = jnp.eye(4, dtype=M.dtype), [jnp.ones((), M.dtype)], jnp.eye(4, dtype=M.dtype)
    for k in range(1, 5):
        MN = M @ N
        c.append(-jnp.trace(MN) / k)
        N = MN + c[-1] * eye
    c = jnp.stack(c)
    p = lambda z: (((z + c[1]) * z + c[2]) * z + c[3]) * z + c[4]
    size = 1 + jnp.max(jnp.abs(c[1:]))

    def step(z, _):
        gap = z[:, None] - z[None, :] + jnp.eye(4)
        gap = jnp.where(jnp.abs(gap) < 1e-30, 1e-30, gap)
        return z - p(z) / jnp.prod(gap, 1), None

    start = jnp.minimum(size, 1 + jnp.sqrt(size)) * jnp.exp(1j * (jnp.arange(4) * jnp.pi / 2 + 0.4))
    z = jax.lax.stop_gradient(jax.lax.scan(step, start.astype(M.dtype), None, length=60)[0])
    slope = ((4 * z + 3 * c[1]) * z + 2 * c[2]) * z + c[3]
    flat = jnp.abs(slope) < 1e-8 * size
    return jnp.where(flat, z, z - p(z) / jnp.where(flat, 1, slope))


def general_halfspace(eps, xi) -> HalfSpaceModes:
    """Any tensor. Two equal wavevectors (an optic axis along ``k``) leave the fields undefined; ``flags[0]`` reports it. Use the other two paths there."""
    eps = jnp.asarray(eps) + 0j
    q = _eigenvalues(delta_matrix(eps, xi))
    E = jax.vmap(field_from_q, (None, None, 0))(eps, xi, q)
    gap = jnp.abs(q[:, None] - q[None, :]) + jnp.eye(4)
    loss = jnp.linalg.eigvalsh((eps - jnp.conj(eps.T)) / 2j)
    fine = 1e2 * jnp.finfo(gap.dtype).eps * jnp.max(jnp.abs(eps))
    return _finish(q, jax.vmap(_psi, (0, None, 0))(E, xi, q).T, loss[0] < -fine, jnp.min(gap) < 1e-6)


def halfspace_modes(medium, xi) -> HalfSpaceModes:
    """Waves of an ``IsotropicHalfSpace``, an ``AnisotropicHalfSpace`` or of a number (the index); ready-made ``HalfSpaceModes`` pass through."""
    if isinstance(medium, HalfSpaceModes):
        return medium
    if isinstance(medium, AnisotropicHalfSpace):
        return general_halfspace(medium.eps, xi) if medium.eps_o is None else uniaxial_modes(medium.eps, medium.eps_o, medium.eps_e, xi)
    return isotropic_halfspace(medium.n if isinstance(medium, IsotropicHalfSpace) else medium, xi)


def transmittance_total(t, modes_in: HalfSpaceModes, modes_ex: HalfSpaceModes) -> Array:
    """Transmitted power per input channel ``(2,)``, with the interference of two evanescent or lossy waves in the exit medium."""
    return mode_flux(modes_ex.W[:, :2] @ t) / modes_in.Sz[:2]

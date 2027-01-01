"""Berreman's 4x4 matrix (D. W. Berreman, J. Opt. Soc. Am. 62, 502 (1972)).

With ``H`` times the vacuum impedance, time factor ``exp(-i w t)`` and in-plane wavevector ``k0 xi`` along ``x``, the four continuous field components
``Psi = (E_x, H_y, E_y, -H_x)`` obey ``dPsi/dz = i k0 Delta Psi``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

__all__ = ["delta_matrix", "delta_matrix_bianisotropic", "propagator"]


def delta_matrix(eps, xi, *, mu=None, xi_me=None, zeta_me=None) -> Array:
    """``Delta (..., 4, 4)`` from ``eps (..., 3, 3)``. The optional tensors are explained at :func:`delta_matrix_bianisotropic`."""
    eps = jnp.asarray(eps)
    if not (mu is None and xi_me is None and zeta_me is None):
        one, zero = jnp.broadcast_to(jnp.eye(3, dtype=eps.dtype), eps.shape), jnp.zeros_like(eps)
        return delta_matrix_bianisotropic(eps, one if mu is None else mu, zero if xi_me is None else xi_me, zero if zeta_me is None else zeta_me, xi)
    e = [[eps[..., i, j] for j in range(3)] for i in range(3)]
    e33, xi = 1 / e[2][2], jnp.asarray(xi)
    zero, one = jnp.zeros_like(e33 * xi), jnp.ones_like(e33 * xi)
    rows = [
        [-xi * e[2][0] * e33, 1 - xi * xi * e33, -xi * e[2][1] * e33, zero],
        [e[0][0] - e[0][2] * e[2][0] * e33, -xi * e[0][2] * e33, e[0][1] - e[0][2] * e[2][1] * e33, zero],
        [zero, zero, zero, one],
        [e[1][0] - e[1][2] * e[2][0] * e33, -xi * e[1][2] * e33, e[1][1] - e[1][2] * e[2][1] * e33 - xi * xi, zero],
    ]
    return jnp.stack([jnp.stack([jnp.broadcast_to(x, zero.shape) for x in row], -1) for row in rows], -2)


def delta_matrix_bianisotropic(eps, mu, xi_me, zeta_me, xi) -> Array:
    """The same matrix for ``D = eps E + xi_me H`` and ``B = zeta_me E + mu H`` (relative tensors, each ``(..., 3, 3)``).

    ``E_z`` and ``H_z`` follow from ``D_z = -xi H_y`` and ``B_z = xi E_y``.
    """
    eps, mu, xi_me, zeta_me = jnp.broadcast_arrays(*(jnp.asarray(t) + 0j for t in (eps, mu, xi_me, zeta_me)))
    C = jnp.concatenate([jnp.concatenate([eps, xi_me], -1), jnp.concatenate([zeta_me, mu], -1)], -2)
    lead = jnp.broadcast_shapes(eps.shape[:-2], jnp.shape(xi))
    xi = jnp.broadcast_to(jnp.asarray(xi), lead)
    C = jnp.broadcast_to(C, lead + (6, 6))
    p, s = jnp.array([0, 1, 3, 4]), jnp.array([2, 5])  # (Ex, Ey, Hx, Hy) and (Ez, Hz)
    A, B = C[..., s, :][..., :, s], C[..., s, :][..., :, p]
    det = A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    adjoint = jnp.stack([jnp.stack([A[..., 1, 1], -A[..., 0, 1]], -1), jnp.stack([-A[..., 1, 0], A[..., 0, 0]], -1)], -2)
    G = jnp.zeros(lead + (2, 4), C.dtype).at[..., 0, 3].set(-xi).at[..., 1, 1].set(xi)
    normal = adjoint @ (G - B) / det[..., None, None]
    rows, sign = jnp.array([4, 0, 3, 1]), jnp.array([1, 1, -1, 1])[:, None]  # B_y, D_x, -B_x, D_y
    direct = sign * C[..., rows, :][..., :, p]
    coupled = (sign * C[..., rows, :][..., :, s]).at[..., 0, 0].add(xi).at[..., 3, 1].add(-xi)
    m = direct + coupled @ normal
    return jnp.stack([m[..., 0], m[..., 3], m[..., 1], -m[..., 2]], -1)  # columns (Ex, Ey, Hx, Hy) -> (Ex, Hy, Ey, -Hx)


def _diagonal_propagator(eps, xi, phase):
    x, y, z = eps[0, 0], eps[1, 1], eps[2, 2]
    s2, p2 = y - xi * xi, x * (1 - xi * xi / z)

    def cos_sinc(q2):
        a = q2 * phase * phase
        small = jnp.abs(a) < 1e-6
        root = jnp.sqrt(jnp.where(small, 1.0, a) + 0j)
        return jnp.where(small, 1 - a / 2, jnp.cos(root)), jnp.where(small, 1 - a / 6, jnp.sin(root) / root)

    (cs, ss), (cp, sp) = cos_sinc(s2), cos_sinc(p2)
    i = 1j * phase
    out = jnp.zeros((4, 4), cs.dtype)
    out = out.at[0, 0].set(cp).at[1, 1].set(cp).at[0, 1].set(i * sp * (1 - xi * xi / z)).at[1, 0].set(i * sp * x)
    return out.at[2, 2].set(cs).at[3, 3].set(cs).at[2, 3].set(i * ss).at[3, 2].set(i * ss * s2)


def propagator(eps, xi, d, k0, *, kind: str = "general", mu=None, xi_me=None, zeta_me=None) -> Array:
    """``expm(i k0 d Delta) (4, 4)`` for one layer: ``Psi(z + d) = P Psi(z)``.

    ``kind="isotropic"`` or ``"diagonal"`` uses sines and cosines instead of the matrix exponential; the caller vouches for the shape of ``eps``.
    """
    if kind in ("isotropic", "diagonal"):
        if not (mu is None and xi_me is None and zeta_me is None):
            raise ValueError("mu, xi_me and zeta_me need kind='general'")
        return _diagonal_propagator(jnp.asarray(eps) + 0j, xi, k0 * d)
    if kind != "general":
        raise ValueError(f"kind must be 'general', 'isotropic' or 'diagonal', got {kind!r}")
    return jax.scipy.linalg.expm(1j * k0 * d * delta_matrix(eps, xi, mu=mu, xi_me=xi_me, zeta_me=zeta_me), max_squarings=48)

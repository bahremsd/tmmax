"""Scattering matrices of anisotropic layers: numerically stable for any thickness.

Every layer is cut into ``2^s`` thin slices. The transfer matrix of one slice is harmless and becomes a scattering matrix between two thin gaps of a
lossless reference medium; ``s`` star products of the result with itself give the whole layer. No eigenvectors are needed, so equal modes, gyrotropic and
chiral tensors, and gradients make no trouble.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .berreman import delta_matrix

__all__ = ["check_smatrix_stack", "interface_block", "layer_block", "star_product"]

Block = tuple  # (r, t, r_back, t_back), each (2, 2)

_STEPS = 24  # up to 2^24 slices: k0 d |Delta| < 4e6
_LARGEST = 0.25


def _inv2(m):
    det = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
    return jnp.array([[m[1, 1], -m[0, 1]], [-m[1, 0], m[0, 0]]]) / det


def star_product(top: Block, below: Block) -> Block:
    """Two structures on top of each other (R. Redheffer, J. Math. Phys. 41, 1 (1962))."""
    r, t, r_, t_ = top
    s, u, s_, u_ = below
    eye = jnp.eye(2)
    down, up = _inv2(eye - r_ @ s), _inv2(eye - s @ r_)
    return r + t_ @ s @ down @ t, u @ down @ t, s_ + u @ r_ @ up @ u_, t_ @ up @ u_


def _from_transfer(C) -> Block:
    """``C`` maps the amplitudes (forward, backward) below to those above."""
    a = _inv2(C[:2, :2])
    return C[2:, :2] @ a, a, -a @ C[:2, 2:], C[2:, 2:] - C[2:, :2] @ a @ C[:2, 2:]


def interface_block(W_above, W_below) -> Block:
    """Interface between two media whose waves are the columns of ``W``."""
    return _from_transfer(jnp.linalg.solve(W_above, W_below))


def reference_modes(xi):
    """Waves of a medium with normal wavevector 1, and the inverse matrix."""
    n = jnp.sqrt(xi * xi + 1.0 + 0j)
    z, o = jnp.zeros_like(n), jnp.ones_like(n)
    W = jnp.array([[z, 1 / n, z, -1 / n], [z, n, z, n], [o, z, o, z], [o, z, -o, z]])
    inverse = jnp.array([[z, z, o, o], [n, 1 / n, z, z], [z, z, o, -o], [-n, 1 / n, z, z]]) / 2
    return W, inverse


def layer_block(eps, xi, d, k0, *, mu=None, xi_me=None, zeta_me=None) -> Block:
    """One layer between two gaps of the reference medium."""
    W, inverse = reference_modes(xi)
    X = -1j * k0 * d * (inverse @ delta_matrix(eps, xi, mu=mu, xi_me=xi_me, zeta_me=zeta_me) @ W)
    size = lax.stop_gradient(jnp.max(jnp.sum(jnp.abs(X), -1)))
    s = jnp.clip(jnp.ceil(jnp.log2(jnp.maximum(size, 1e-30) / _LARGEST)), 0, _STEPS)
    X = X / 2.0**s
    eye = jnp.eye(4, dtype=X.dtype)
    P = eye
    for n in range(12, 0, -1):  # Taylor series, truncation below 1e-17 for |X| <= 1/4
        P = eye + X @ P / n
    block = _from_transfer(P)

    def double(b, i):
        twice = star_product(b, b)
        return jax.tree.map(lambda x, y: jnp.where(i < s, x, y), twice, b), None

    return lax.scan(double, block, jnp.arange(_STEPS))[0]


def check_smatrix_stack(eps_layers, d, wavelengths) -> list[str]:
    """Warnings for :func:`aniso_rt` with ``method="smatrix"`` (host side)."""
    k0 = 2 * np.pi / np.min(np.asarray(wavelengths))
    size = k0 * np.asarray(d) * (np.abs(np.asarray(eps_layers)).max((-1, -2)) + 1)
    out = []
    if size.max(initial=0) > _LARGEST * 2**_STEPS:
        out.append("a layer is thicker than the solver can slice; treat it as incoherent")
    if size.max(initial=0) > 1e3 and jnp.result_type(float) == jnp.float32:
        out.append("thick layers need double precision: jax.config.update('jax_enable_x64', True)")
    return out

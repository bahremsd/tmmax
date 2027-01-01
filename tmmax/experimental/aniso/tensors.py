"""Permittivity tensors in the laboratory frame.

``z`` points into the stack and ``x`` lies in the plane of incidence. ``theta`` is the angle of an axis from ``z`` and ``phi`` its azimuth from ``x``, in
radians. Everything broadcasts and returns ``(..., 3, 3)``. A tensor of a crystal is symmetric, not Hermitian, when the crystal absorbs.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

__all__ = ["biaxial_eps", "diagonal_eps", "isotropic_eps", "rotate_eps", "rotation_matrix", "uniaxial_eps", "unit_vector"]


def _stack3(rows) -> Array:
    flat = jnp.broadcast_arrays(*(jnp.asarray(x) for row in rows for x in row))
    dtype = jnp.result_type(*flat)
    return jnp.stack([x.astype(dtype) for x in flat], -1).reshape(flat[0].shape + (3, 3))


def unit_vector(theta, phi) -> Array:
    """``(sin theta cos phi, sin theta sin phi, cos theta)``, ``(..., 3)``."""
    theta, phi = jnp.asarray(theta), jnp.asarray(phi)
    return jnp.stack(jnp.broadcast_arrays(jnp.sin(theta) * jnp.cos(phi), jnp.sin(theta) * jnp.sin(phi), jnp.cos(theta)), -1)


def diagonal_eps(n_x, n_y, n_z) -> Array:
    """Principal axes along the laboratory axes; arguments are indices, not permittivities."""
    x, y, z = (jnp.asarray(n) ** 2 for n in (n_x, n_y, n_z))
    return _stack3([[x, 0, 0], [0, y, 0], [0, 0, z]])


def isotropic_eps(n) -> Array:
    """``n^2`` times the unit matrix."""
    return diagonal_eps(n, n, n)


def uniaxial_eps(n_o, n_e, *, theta=0.0, phi=0.0) -> Array:
    """``n_o^2 I + (n_e^2 - n_o^2) a a^T`` with the optic axis ``a`` in the direction ``(theta, phi)``."""
    o, e = jnp.asarray(n_o) ** 2, jnp.asarray(n_e) ** 2
    a = unit_vector(theta, phi)
    return o[..., None, None] * jnp.eye(3, dtype=a.dtype) + (e - o)[..., None, None] * a[..., :, None] * a[..., None, :]


def rotation_matrix(alpha, beta, gamma) -> Array:
    """``Rz(alpha) Rx(beta) Rz(gamma)``: the columns are the crystal axes in the laboratory frame."""

    def about_z(t):
        return _stack3([[jnp.cos(t), -jnp.sin(t), 0.0], [jnp.sin(t), jnp.cos(t), 0.0], [0.0, 0.0, 1.0]])

    b = jnp.asarray(beta)
    about_x = _stack3([[1.0, 0.0, 0.0], [0.0, jnp.cos(b), -jnp.sin(b)], [0.0, jnp.sin(b), jnp.cos(b)]])
    return about_z(jnp.asarray(alpha)) @ about_x @ about_z(jnp.asarray(gamma))


def rotate_eps(eps, R) -> Array:
    """``R eps R^T``."""
    return R @ eps @ jnp.swapaxes(R, -1, -2)


def biaxial_eps(n_a, n_b, n_c, *, euler=(0.0, 0.0, 0.0)) -> Array:
    """Three principal indices and z-x-z Euler angles ``(..., 3)``."""
    e = jnp.asarray(euler)
    return rotate_eps(diagonal_eps(n_a, n_b, n_c), rotation_matrix(e[..., 0], e[..., 1], e[..., 2]))

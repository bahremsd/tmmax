"""Mueller matrices, generalized ellipsometry and circular polarization from Jones matrices in the basis (s, p), ``[out, in]``.

Conventions: ``rho = tan(psi) exp(-i delta)`` as in :mod:`tmmax.ellipsometry`; right-handed circular light turns clockwise for an observer who looks at the
source (``handedness="optics"``). In the (s, p) basis that is ``(1, i) / sqrt(2)``, for waves in both directions.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from ...ellipsometry import jones_to_mueller, psi_delta_from_rho
from .solver import JonesRT

__all__ = [
    "GEResult",
    "circular_asymmetry",
    "circular_basis_matrix",
    "circular_rt",
    "generalized_ellipsometry",
    "isotropic_jones",
    "mueller_from_jones",
    "mueller_rt",
    "offdiagonal_block_norm",
    "swap_basis",
    "to_circular_basis",
]


def swap_basis(J) -> Array:
    """(s, p) to (p, s) and back."""
    return jnp.asarray(J)[..., ::-1, ::-1]


def isotropic_jones(r_s, r_p) -> Array:
    """Jones matrix ``diag(r_s, r_p)``."""
    r_s, r_p = jnp.broadcast_arrays(jnp.asarray(r_s), jnp.asarray(r_p))
    return jnp.stack([jnp.stack([r_s, jnp.zeros_like(r_s)], -1), jnp.stack([jnp.zeros_like(r_p), r_p], -1)], -2)


def mueller_from_jones(J, *, basis: str = "sp", s34_sign: int = -1) -> Array:
    """Mueller matrix ``(..., 4, 4)``; the Stokes vector counts p light as positive Q, as in :func:`tmmax.ellipsometry.jones_to_mueller`."""
    return jones_to_mueller(swap_basis(J) if basis == "sp" else J, s34_sign=s34_sign)


def mueller_rt(rt: JonesRT, *, mode: str = "reflection", normalized: bool = False, s34_sign: int = -1) -> Array:
    """Mueller matrix of the reflected or transmitted light. ``M[0, 0]`` is the power for unpolarized light.

    For transmission the exit medium must be isotropic and must not absorb, so that s and p carry their power independently.
    """
    if mode == "reflection":
        J, power = rt.r, rt.R
    elif mode == "transmission":
        J, power = rt.t, rt.T
    else:
        raise ValueError(f"mode must be 'reflection' or 'transmission', got {mode!r}")
    size = jnp.abs(J)
    J = jnp.where(size > 0, J * jnp.sqrt(jnp.maximum(power, 0)) / jnp.where(size > 0, size, 1), 0)
    M = mueller_from_jones(J, s34_sign=s34_sign)
    return M / M[..., :1, :1] if normalized else M


class GEResult(NamedTuple):
    """Angles in radians of ``r_pp / r_ss``, ``r_ps / r_pp`` and ``r_sp / r_ss`` (first letter: outgoing wave)."""

    psi_pp: Array
    delta_pp: Array
    psi_ps: Array
    delta_ps: Array
    psi_sp: Array
    delta_sp: Array


def _ratio(a, b):
    zero = b == 0
    return jnp.where(zero, 0, a / jnp.where(zero, 1, b))


def generalized_ellipsometry(r, *, delta_range: str = "0_2pi") -> GEResult:
    """Generalized ellipsometric angles (M. Schubert, Phys. Rev. B 53, 4265 (1996)) of ``r (..., 2, 2)`` or of a ``JonesRT``."""
    r = r.r if isinstance(r, JonesRT) else jnp.asarray(r)
    ss, pp, ps, sp = r[..., 0, 0], r[..., 1, 1], r[..., 1, 0], r[..., 0, 1]
    out = []
    for x in (_ratio(pp, ss), _ratio(ps, pp), _ratio(sp, ss)):
        out.extend(psi_delta_from_rho(x, delta_range=delta_range))
    return GEResult(*out)


def circular_basis_matrix(*, handedness: str = "optics") -> Array:
    """Columns: right-handed and left-handed light in the basis (s, p). ``"ieee"`` swaps the names."""
    if handedness not in ("optics", "ieee"):
        raise ValueError(f"handedness must be 'optics' or 'ieee', got {handedness!r}")
    U = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    return jnp.asarray(U if handedness == "optics" else U[:, ::-1])


def to_circular_basis(J, *, handedness: str = "optics") -> Array:
    """``U^-1 J U`` with the indices (R, L). A mirror swaps the handedness: its matrix is off-diagonal."""
    U = circular_basis_matrix(handedness=handedness)
    return jnp.conj(U.T) @ jnp.asarray(J) @ U


def circular_rt(J, *, handedness: str = "optics") -> Array:
    """Powers ``[out, in]`` in (R, L). For transmission into another medium multiply with the ratio of the power flows."""
    return jnp.abs(to_circular_basis(J, handedness=handedness)) ** 2


def circular_asymmetry(powers) -> Array:
    """``(P_R - P_L) / (P_R + P_L)`` where ``P_R`` is the whole power that comes from right-handed input."""
    total = jnp.sum(powers, -2)
    return (total[..., 0] - total[..., 1]) / (total[..., 0] + total[..., 1])


def offdiagonal_block_norm(M) -> Array:
    """Size of the two 2x2 blocks that couple (I, Q) to (U, V); 0 for every isotropic sample."""
    return jnp.sqrt(jnp.sum(M[..., :2, 2:] ** 2, (-1, -2)) + jnp.sum(M[..., 2:, :2] ** 2, (-1, -2)))

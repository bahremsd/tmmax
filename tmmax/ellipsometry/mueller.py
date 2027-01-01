"""Mueller matrices in the basis (p, s) and depolarization measures."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from .quantities import NCS, PolarizedIntensities, _amplitudes, ncs_from_intensities

__all__ = [
    "depolarization_index",
    "jones_to_mueller",
    "mueller",
    "mueller_from_intensities",
    "mueller_from_ncs",
    "normalize_mueller",
]

_A = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1j, -1j, 0]])


def _handedness(M, s34_sign):
    """``s34_sign`` is ``M[2,3] / S``: -1 for the Stokes V of ``_A``, +1 for the other handedness."""
    if s34_sign == -1:
        return M
    if s34_sign == 1:
        flip = np.diag([1.0, 1, 1, -1])
        return flip @ M @ flip
    raise ValueError(f"s34_sign must be -1 or 1, got {s34_sign!r}")


def jones_to_mueller(J, *, s34_sign: int = -1) -> Array:
    """Mueller matrix ``(..., 4, 4)`` of a Jones matrix ``(..., 2, 2)`` in the basis (p, s); no depolarization."""
    J = jnp.asarray(J)
    kron = jnp.einsum("...ij,...kl->...ikjl", J, jnp.conj(J)).reshape(J.shape[:-2] + (4, 4))
    return _handedness(jnp.real(_A @ kron @ (_A.conj().T / 2)), s34_sign)


def mueller_from_ncs(x: NCS, *, s34_sign: int = -1, intensity=None) -> Array:
    """Mueller matrix of an isotropic sample, normalised to ``M[0,0] = 1`` or scaled by ``intensity``."""
    N, C, S = jnp.broadcast_arrays(*x)
    one, zero = jnp.ones_like(N), jnp.zeros_like(N)
    rows = [[one, -N, zero, zero], [-N, one, zero, zero], [zero, zero, C, -S], [zero, zero, S, C]]
    M = _handedness(jnp.stack([jnp.stack(r, -1) for r in rows], -2), s34_sign)
    return M if intensity is None else M * jnp.asarray(intensity)[..., None, None]


def mueller_from_intensities(x: PolarizedIntensities, *, s34_sign: int = -1) -> Array:
    """Mueller matrix of averaged intensities (partly depolarized light), ``M[0,0] = (R_pp + R_ss) / 2``."""
    return mueller_from_ncs(ncs_from_intensities(x), s34_sign=s34_sign, intensity=(x.R_pp + x.R_ss) / 2)


def mueller(pair, *, mode: str = "reflection", normalized: bool = True, s34_sign: int = -1) -> Array:
    """Mueller matrix of a coherent isotropic stack from its ``PolPair``."""
    s, p = _amplitudes(pair, mode)
    zero = jnp.zeros_like(s)
    J = jnp.stack([jnp.stack([p, zero], -1), jnp.stack([zero, s], -1)], -2)
    M = jones_to_mueller(J, s34_sign=s34_sign)
    return normalize_mueller(M) if normalized else M


def normalize_mueller(M) -> Array:
    """Divide by ``M[0, 0]``."""
    return M / M[..., :1, :1]


def depolarization_index(M) -> Array:
    """Gil and Bernabeu index: 1 for a non-depolarizing sample, 0 for an ideal depolarizer."""
    m2 = M[..., 0, 0] ** 2
    return jnp.sqrt((jnp.sum(M**2, axis=(-2, -1)) - m2) / (3 * m2))

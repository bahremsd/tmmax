"""Chiral (Pasteur) and other bianisotropic layers: ``D = eps E + xi_me H``, ``B = zeta_me E + mu H`` with relative tensors.

Sign of ``kappa``, with ``exp(-i w t)``: the wave with ``E ~ (1, +i)`` in ``(x, y)`` that travels along ``+z`` has the index ``n0 + kappa``. In the optics
convention (observer looking at the source) that wave is left-handed. Linear polarization turns by ``2 pi kappa d / wavelength``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["MagnetoElectric", "check_bianisotropic", "circular_indices", "pasteur_tensors"]


class MagnetoElectric(NamedTuple):
    """Relative tensors ``(..., N, 3, 3)`` of all layers; ``None`` stands for ``mu = 1`` or no coupling."""

    mu: Array | None = None
    xi_me: Array | None = None
    zeta_me: Array | None = None


def pasteur_tensors(kappa) -> tuple[Array, Array]:
    """``(i kappa I, -i kappa I)`` for the chirality ``kappa (...)``."""
    x = 1j * jnp.asarray(kappa)[..., None, None] * jnp.eye(3)
    return x, -x


def circular_indices(n0, kappa) -> tuple[Array, Array]:
    """Indices ``(n0 + kappa, n0 - kappa)`` of the two circular waves."""
    return jnp.asarray(n0) + kappa, jnp.asarray(n0) - kappa


def check_bianisotropic(eps, mu, xi_me, zeta_me) -> list[str]:
    """Remarks on one material (host side)."""
    eps, mu, a, b = (np.asarray(x) for x in (eps, mu, xi_me, zeta_me))
    C = np.block([[eps, a], [b, mu]])
    out = []
    if not np.allclose(a, -np.swapaxes(b, -1, -2)):
        out.append("not reciprocal: xi_me is not -zeta_me^T")
    if not np.allclose(C, C.conj().T):
        out.append("not Hermitian: the medium absorbs or amplifies")
    if np.linalg.eigvalsh((C - C.conj().T) / 2j).min() < -1e-9:
        out.append("the medium amplifies")
    if abs(eps[2, 2] * mu[2, 2] - a[2, 2] * b[2, 2]) < 1e-6:
        out.append("eps_zz mu_zz = xi_zz zeta_zz: the matrix diverges")
    kappa, n = abs(np.trace(a - b)) / 6, abs(np.sqrt(np.trace(eps) * np.trace(mu) + 0j)) / 3
    if kappa >= n:
        out.append("|kappa| is not smaller than the index")
    return out

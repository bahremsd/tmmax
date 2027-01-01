"""Quadrature nodes and the one weighted average that every instrument effect uses (nodes are built on the host)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["FWHM_PER_SIGMA", "angle_average", "gauss_hermite", "gauss_legendre", "unit_nodes", "weighted_average"]

FWHM_PER_SIGMA = 2 * math.sqrt(2 * math.log(2))


def gauss_legendre(n: int, lo: float = 0.0, hi: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights on ``[lo, hi]``; the weights add up to ``hi - lo``."""
    x, w = np.polynomial.legendre.leggauss(n)
    return lo + (hi - lo) * (x + 1) / 2, w * (hi - lo) / 2


def gauss_hermite(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of the standard normal distribution (mean 0, standard deviation 1)."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()


def unit_nodes(n: int, shape: str) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of a distribution with mean 0 and standard deviation 1: ``"gaussian"`` or ``"uniform"``."""
    if shape == "gaussian":
        return gauss_hermite(n)
    if shape == "uniform":
        return gauss_legendre(n, -math.sqrt(3), math.sqrt(3))[0], gauss_legendre(n)[1]
    raise ValueError(f"shape must be 'gaussian' or 'uniform', got {shape!r}")


def weighted_average(tree, weights, *, axis: int = 0):
    """``sum_k w_k x_k`` over ``axis`` of every leaf. Average powers, never phases or complex amplitudes."""
    w = jnp.asarray(weights)
    return jax.tree_util.tree_map(lambda x: jnp.tensordot(w.astype(jnp.real(x).dtype), x, axes=(0, axis)), tree)


angle_average = weighted_average

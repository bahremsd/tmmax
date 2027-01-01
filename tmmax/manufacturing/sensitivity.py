"""First- and second-order error propagation. Good for small errors; check large ones with Monte Carlo."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .monte_carlo import call

__all__ = [
    "RankResult",
    "directional_shift",
    "layer_sensitivity_ranking",
    "linear_error_std",
    "second_order_mean_shift",
    "thickness_jacobian",
]


class RankResult(NamedTuple):
    """``order`` lists the layers with the most harmful errors first."""

    score: Array
    order: Array


def _real(thickness):
    return jnp.asarray(thickness, jnp.result_type(float, jnp.asarray(thickness).dtype))


def thickness_jacobian(observable, thickness, *, data=None, relative: bool = False, mode: str = "fwd") -> Any:
    """``d observable / d thickness`` per metre, on a last axis ``(..., N)``. Pure.

    ``relative=True`` gives the change per unit of relative error. ``mode="rev"`` suits scalar observables of many layers.
    """
    d = _real(thickness)
    jac = {"fwd": jax.jacfwd, "rev": jax.jacrev}[mode](lambda x: call(observable, x, data))(d)
    return jax.tree_util.tree_map(lambda j: j * d, jac) if relative else jac


def linear_error_std(jac, covariance) -> Any:
    """Standard deviation ``sqrt(diag(J C J^T))`` for a thickness covariance ``(N, N)``. Pure."""

    def leaf(J):
        var = jnp.sum((J @ covariance) * J, axis=-1)
        return jnp.where(var > 0, jnp.sqrt(jnp.where(var > 0, var, 1)), 0)

    return jax.tree_util.tree_map(leaf, jac)


def layer_sensitivity_ranking(jac: Array, sigma, *, reduce: str = "rms", band_mask=None) -> RankResult:
    """Order the layers by the error each one causes, over all points or those in ``band_mask``. Pure."""
    x = jnp.abs(jac * jnp.asarray(sigma)).reshape(-1, jac.shape[-1])
    w = jnp.ones(x.shape[0], x.dtype) if band_mask is None else jnp.broadcast_to(band_mask, jac.shape[:-1]).reshape(-1).astype(x.dtype)
    if reduce == "rms":
        score = jnp.sqrt(w @ x**2 / jnp.sum(w))
    elif reduce == "max":
        score = jnp.max(x * w[:, None], axis=0)
    else:
        raise ValueError(f"reduce must be 'rms' or 'max', got {reduce!r}")
    return RankResult(score, jnp.argsort(-score))


def directional_shift(observable, thickness, direction, *, data=None) -> Any:
    """First-order change for the thickness change ``direction (N,)`` in metres: ``J @ direction`` without ``J``. Pure."""
    d = _real(thickness)
    return jax.jvp(lambda x: call(observable, x, data), (d,), (jnp.asarray(direction, d.dtype),))[1]


def second_order_mean_shift(observable, thickness, sigma=None, *, covariance=None, data=None) -> Any:
    """Expected change of the mean, ``0.5 tr(H C)``: errors lower a maximum even when every first derivative is zero. Pure.

    Give ``sigma`` (metres, independent errors) or ``covariance``.
    """
    if (sigma is None) == (covariance is None):
        raise ValueError("give sigma or covariance, exactly one of them")
    d = _real(thickness)
    if covariance is None:
        directions = jnp.diag(jnp.broadcast_to(jnp.asarray(sigma, d.dtype), d.shape))
    else:
        w, V = jnp.linalg.eigh(jnp.asarray(covariance, d.dtype))
        directions = (V * jnp.sqrt(jnp.maximum(w, 0))).T
    f = lambda x: call(observable, x, data)  # noqa: E731

    def curvature(u):
        slope = lambda x: jax.jvp(f, (x,), (u,))[1]  # noqa: E731
        return jax.jvp(slope, (d,), (u,))[1]

    return jax.tree_util.tree_map(lambda x: 0.5 * jnp.sum(x, 0), jax.vmap(curvature)(directions))

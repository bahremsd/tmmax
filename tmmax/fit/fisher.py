"""Error bars before the measurement: Fisher information, sensitivities and the choice of angles."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.flatten_util import ravel_pytree

__all__ = [
    "UncertaintyPrediction",
    "fisher_information",
    "jacobian",
    "predicted_uncertainty",
    "select_measurements",
    "sensitivity_map",
]


class UncertaintyPrediction(NamedTuple):
    """Smallest reachable errors (Cramer-Rao bound) at the given parameters."""

    sigma: Any  # same structure as params; inf where the data say nothing
    covariance: Array
    correlation: Array
    condition: Array  # condition number of the scaled information matrix


def _flat(forward, params, args):
    p0, unravel = ravel_pytree(params)
    return p0, lambda p: ravel_pytree(forward(unravel(p), *args))[0], unravel


def jacobian(forward, params, *args) -> Array:
    """``d forward / d params`` as ``(n_data, n_params)``; ``forward(params, *args)`` returns any pytree of real arrays."""
    p0, f, _ = _flat(forward, params, args)
    return jax.jacfwd(f)(p0)


def fisher_information(forward, params, *args, sigma) -> Array:
    """``J^T diag(1/sigma^2) J``. ``sigma`` is a number or broadcasts against the output of ``forward``. Pure."""
    J = jacobian(forward, params, *args)
    out = jax.eval_shape(lambda p: forward(p, *args), params)
    leaves = jax.tree_util.tree_leaves(out)
    given = jax.tree_util.tree_leaves(sigma)
    given = given * len(leaves) if len(given) == 1 else given
    s = jnp.concatenate([jnp.broadcast_to(jnp.asarray(g), leaf.shape).ravel() for g, leaf in zip(given, leaves)])
    W = J / s[:, None]
    return W.T @ W


def predicted_uncertainty(forward, params, *args, sigma, rcond: float = 1e-12) -> UncertaintyPrediction:
    """Standard errors that a fit to data with noise ``sigma`` will reach at best. Pure."""
    F = fisher_information(forward, params, *args, sigma=sigma)
    p0, unravel = ravel_pytree(params)
    scale = jnp.sqrt(jnp.diag(F))
    blind = scale == 0
    unit = jnp.where(blind, 1, scale)
    w, V = jnp.linalg.eigh(F / unit[:, None] / unit[None, :])
    keep = w > rcond * jnp.max(w)
    inv = (V * jnp.where(keep, 1 / jnp.where(keep, w, 1), 0)) @ V.T
    lost = (V**2 @ jnp.where(keep, 0, 1.0)) > 1e-6  # parameters with a share in a direction the data cannot see
    cov = inv / unit[:, None] / unit[None, :]
    se = jnp.sqrt(jnp.maximum(jnp.diag(cov), 0))
    safe = jnp.where(se > 0, se, 1)
    sigma_p = jnp.where(blind | lost, jnp.inf, se).astype(p0.dtype)
    condition = jnp.max(w) / jnp.maximum(jnp.min(w), jnp.finfo(w.dtype).tiny)
    return UncertaintyPrediction(unravel(sigma_p), cov, cov / safe[:, None] / safe[None, :], condition)


def sensitivity_map(forward, params, *args) -> Any:
    """The derivative of every output with respect to every parameter, on a last axis of length ``n_params``. Pure."""
    p0, unravel = ravel_pytree(params)
    return jax.jacfwd(lambda p: forward(unravel(p), *args))(p0)


def select_measurements(F_candidates, k: int, *, criterion: str = "D") -> Array:
    """Greedy choice of ``k`` candidates from their information matrices ``(n_candidates, P, P)`` (host side).

    ``"D"`` maximises ``log det``, ``"A"`` minimises the trace of the inverse. Information adds up, so each step adds the
    candidate that helps most.
    """
    if criterion not in ("D", "A"):
        raise ValueError(f"criterion must be 'D' or 'A', got {criterion!r}")
    F = np.asarray(F_candidates, float)
    unit = np.sqrt(np.einsum("cii->i", F))
    unit = np.where(unit > 0, unit, 1)
    F = F / unit[:, None] / unit[None, :]
    total, chosen = 1e-9 * np.eye(F.shape[-1]), []
    for _ in range(k):
        w = np.linalg.eigvalsh(total + F)
        score = np.log(w).sum(-1) if criterion == "D" else -(1 / w).sum(-1)
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
        total = total + F[chosen[-1]]
    return jnp.asarray(chosen, jnp.int32)

"""Objective terms, smooth reductions and one shared evaluation grid.

A term is ``fn(obs, data)`` with everything it needs in ``data``. Several terms look at one ``obs``, so the solver runs
once per step whatever the number of targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = [
    "Term",
    "UnionGrid",
    "objective",
    "power_mean",
    "required_outputs",
    "residuals",
    "smooth_max",
    "smooth_min",
    "softplus_hinge",
    "take",
    "union_grid",
]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["data", "weight", "index"],
    meta_fields=["fn", "needs", "kind", "name"],
)
@dataclass(frozen=True, eq=False)
class Term:
    """One contribution to an objective. ``fn`` must be a module-level function."""

    fn: Callable[[Any, Any], Array]  # fn(obs, data) -> scalar, or (k,) residuals
    data: Any = None  # targets and masks (arrays, traced)
    weight: Any = 1.0  # >= 0
    needs: frozenset = frozenset({"rt"})  # static core outputs this term reads
    kind: str = "scalar"  # "scalar" or "residual"
    index: tuple | None = None  # (angle_index, wl_index) into the union grid; None sees the whole obs
    name: str = ""


def _observe(term, obs):
    return obs if term.index is None else take(obs, *term.index)


def objective(terms: Sequence[Term], obs) -> Array:
    """``sum(weight * f)`` over scalar terms plus ``sum(weight * sum(r^2))`` over residual terms."""
    total = 0.0
    for term in terms:
        value = term.fn(_observe(term, obs), term.data)
        total = total + term.weight * (value if term.kind == "scalar" else jnp.sum(value * value))
    return total  # type: ignore[return-value]


def residuals(terms: Sequence[Term], obs) -> Array:
    """All residuals ``sqrt(weight) * r`` in one vector, for least-squares solvers."""
    scalar = [t.name or t.fn.__name__ for t in terms if t.kind != "residual"]
    if scalar:
        raise ValueError(f"terms {scalar} are scalar; least squares needs kind='residual'")
    return jnp.concatenate([jnp.sqrt(t.weight) * jnp.ravel(t.fn(_observe(t, obs), t.data)) for t in terms])


def required_outputs(terms: Sequence[Term]) -> frozenset:
    """Union of the core outputs that the terms need (static)."""
    return frozenset().union(*(t.needs for t in terms))


class UnionGrid(NamedTuple):
    """Sorted union of several target grids and the position of every target in it."""

    wavelengths: Array
    angles: Array
    wl_index: tuple
    angle_index: tuple


def _union(grids, atol, rtol=1e-9):
    grids = [np.atleast_1d(np.asarray(g, float)) for g in grids]
    values = np.unique(np.concatenate(grids))
    keep = np.concatenate([[True], np.diff(values) > np.maximum(atol, rtol * np.abs(values[1:]))])
    values = values[keep]
    index = tuple(jnp.asarray(np.argmin(np.abs(values[:, None] - g[None]), axis=0), jnp.int32) for g in grids)
    return jnp.asarray(values), index


def union_grid(wavelengths: Sequence, angles: Sequence | None = None, *, atol: float = 1e-15) -> UnionGrid:
    """One grid that holds every target grid (host side). Lists have one entry per term."""
    angles = [0.0] * len(wavelengths) if angles is None else angles
    if len(angles) != len(wavelengths):
        raise ValueError("give one angle grid per wavelength grid")
    wl, wl_index = _union(wavelengths, atol)
    th, angle_index = _union(angles, atol)
    return UnionGrid(wl, th, wl_index, angle_index)


def take(obs, angle_index, wl_index):
    """Select angles and wavelengths on the two leading grid axes ``(n_angles, n_wl, ...)`` of every leaf."""
    return jax.tree_util.tree_map(lambda x: x[angle_index][:, wl_index], obs)


def smooth_max(x, beta, axis=None, *, where=None) -> Array:
    """``log(sum(exp(beta x))) / beta``: between ``max`` and ``max + log(n) / beta``."""
    return jax.scipy.special.logsumexp(beta * jnp.asarray(x), axis=axis, where=where) / beta


def smooth_min(x, beta, axis=None, *, where=None) -> Array:
    """``-smooth_max(-x)``: between ``min - log(n) / beta`` and ``min``."""
    return -smooth_max(-jnp.asarray(x), beta, axis, where=where)


def softplus_hinge(x, beta) -> Array:
    """Smooth ``max(x, 0)``; at most ``log(2) / beta`` too large."""
    return jax.nn.softplus(beta * jnp.asarray(x)) / beta


def power_mean(x, p, axis=None, *, weights=None) -> Array:
    """``(mean |x|^p)^(1/p)``; ``p = 2`` is the rms and a large ``p`` approaches the maximum. Finite gradient at 0."""
    x = jnp.abs(jnp.asarray(x))
    top = jax.lax.stop_gradient(jnp.max(x, axis=axis, keepdims=True))
    top = jnp.where(top > 0, top, 1)
    mean = jnp.average((x / top) ** p, axis=axis, weights=weights)
    safe = jnp.where(mean > 0, mean, 1)
    return jnp.where(mean > 0, safe ** (1 / p), 0) * jnp.squeeze(top, axis=axis)

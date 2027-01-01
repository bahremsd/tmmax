"""Global search by many local solves: random starts, a coarse grid, and a batched driver."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .params import Param, ParamSpace, from_internal, to_internal
from .result import OptResult

__all__ = ["GridScan", "MultiStartResult", "grid_scan", "hit_rate", "multistart", "quasi_opposite", "random_starts"]


class GridScan(NamedTuple):
    """Best local minima of a coarse grid."""

    u: Array  # (top_k, n_free) internal coordinates
    cost: Array  # (top_k,)
    grid_cost: Array  # one axis per scanned parameter


class MultiStartResult(NamedTuple):
    """All local solves and the best one."""

    best: OptResult
    all: OptResult  # leading axis: starts
    order: Array  # (n,) start numbers sorted by value; non-finite values last


def quasi_opposite(key, x, lower, upper) -> Array:
    """Random point between the centre of the box and the mirror image of ``x`` (quasi-opposition learning)."""
    centre, mirror = (lower + upper) / 2, lower + upper - x
    return centre + (mirror - centre) * jax.random.uniform(key, jnp.shape(x), jnp.result_type(float, x))


def _bounds(space, specs):
    leaves = jax.tree_util.tree_leaves(specs, is_leaf=lambda x: x is None or isinstance(x, Param))
    if isinstance(specs, Param):
        leaves = [specs] * len(space.shapes)
    lo, hi = [], []
    for spec, shape in zip(leaves, space.shapes):
        for bound, out in ((spec and spec.lower, lo), (spec and spec.upper, hi)):
            out.append(np.broadcast_to(np.nan if bound is None else np.asarray(bound, float), shape).ravel())
    lo, hi = np.concatenate(lo), np.concatenate(hi)
    free = np.asarray(space.group) >= 0
    if not (np.isfinite(lo[free]).all() and np.isfinite(hi[free]).all()):
        raise ValueError("random starts need finite lower and upper bounds for every free parameter")
    values = np.asarray(space.values)
    return np.where(free, lo, values), np.where(free, hi, values)


def random_starts(key, specs, n: int, *, space: ParamSpace, scheme: str = "uniform", log: bool = False) -> Array:
    """``n`` starting points inside the physical bounds, as internal vectors ``(n, n_free)``.

    ``scheme="quasi-opposite"`` draws half of them and adds their quasi-opposites. ``log=True`` spreads them evenly in the
    logarithm (positive bounds only).
    """
    lo, hi = _bounds(space, specs)
    if log and (lo <= 0).any():
        raise ValueError("log=True needs positive bounds")
    if scheme not in ("uniform", "quasi-opposite"):
        raise ValueError(f"scheme must be 'uniform' or 'quasi-opposite', got {scheme!r}")
    dtype = space.scale.dtype
    a, b = (jnp.asarray(np.log(x) if log else x, dtype) for x in (lo, hi))
    k1, k2 = jax.random.split(key)
    half = n if scheme == "uniform" else (n + 1) // 2
    x = a + (b - a) * jax.random.uniform(k1, (half, a.size), dtype)
    if half < n:
        x = jnp.concatenate([x, quasi_opposite(k2, x, a, b)])[:n]
    x = jnp.exp(x) if log else x

    def internal(row):
        leaves, start = [], 0
        for shape in space.shapes:
            size = int(np.prod(shape, dtype=int))
            leaves.append(row[start : start + size].reshape(shape))
            start += size
        return to_internal(space, space.treedef.unflatten(leaves))

    return jax.vmap(internal)(x)


def grid_scan(fn, params0: dict, grids: dict, data=None, *, space: ParamSpace, top_k=4, chunk_size=None) -> GridScan:
    """Sum of squares of ``fn`` on the outer product of ``grids`` and its ``top_k`` best local minima.

    ``grids`` maps keys of the dict ``params0`` (scalar leaves) to 1-D arrays; all other parameters stay at ``params0``. Choose
    a thickness step below a quarter of the fringe period ``wavelength / (2 n)``.
    """
    names = list(grids)
    axes = [jnp.asarray(grids[name]) for name in names]
    shape = tuple(a.shape[0] for a in axes)
    points = jnp.stack([m.ravel() for m in jnp.meshgrid(*axes, indexing="ij")], axis=-1)

    def place(point):
        return {**params0, **{name: point[i].astype(jnp.result_type(params0[name])) for i, name in enumerate(names)}}

    def cost(point):
        r = jnp.ravel(fn(place(point), data))
        return jnp.sum(r * r)

    if chunk_size is None:
        flat = jax.vmap(cost)(points)
    else:
        flat = jax.lax.map(cost, points, batch_size=chunk_size)
    flat = jnp.where(jnp.isfinite(flat), flat, jnp.inf)
    table = flat.reshape(shape)
    local = jnp.ones(shape, bool)
    for axis in range(len(shape)):
        padded = jnp.pad(table, [(int(a == axis),) * 2 for a in range(len(shape))], constant_values=jnp.inf)
        before = jax.lax.slice_in_dim(padded, 0, shape[axis], axis=axis)
        after = jax.lax.slice_in_dim(padded, 2, shape[axis] + 2, axis=axis)
        local &= (table <= before) & (table <= after)
    # local minima first; other points only fill the list when there are fewer than top_k minima
    rank = jnp.argsort(jnp.where(local.ravel(), flat, jnp.inf), stable=True)[:top_k]
    u = jax.vmap(lambda p: to_internal(space, place(p)))(points[rank])
    return GridScan(u, flat[rank], table)


def multistart(solver, fn, u0s, data=None, *, space: ParamSpace, chunk_size=None, **solver_kw) -> MultiStartResult:
    """Run ``solver(fn, params, data, space=space, **solver_kw)`` from every row of ``u0s (n, n_free)``.

    ``chunk_size=None`` solves one start after the other, which suits solvers with their own stopping rule; ``"all"`` maps all
    starts at once (fixed-step solvers); an integer solves that many at a time.
    """

    def run(u):
        out = solver(fn, from_internal(space, u), data, space=space, **solver_kw)
        # lax.map(batch_size=) cannot reshape empty arrays, so an unused history travels as None
        return out if out.history.size else out._replace(history=None)

    if chunk_size == "all":
        results = jax.vmap(run)(u0s)
    else:
        results = jax.lax.map(run, u0s, batch_size=chunk_size)
    if results.history is None:
        results = results._replace(history=jnp.zeros((u0s.shape[0], 0), results.value.dtype))
    value = jnp.where(jnp.isfinite(results.value), results.value, jnp.inf)
    order = jnp.argsort(value, stable=True).astype(jnp.int32)
    best = jax.tree_util.tree_map(lambda x: x[order[0]], results)
    return MultiStartResult(best, results, order)


def hit_rate(result: MultiStartResult, rtol: float = 1e-3, atol: float = 0.0) -> Array:
    """Fraction of the starts that ended within ``rtol`` of the best value."""
    return jnp.mean(result.all.value <= result.best.value * (1 + rtol) + atol)

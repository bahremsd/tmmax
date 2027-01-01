"""Differential evolution with quasi-opposite initialisation and an optional gradient polish."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .lm import levenberg_marquardt
from .multistart import quasi_opposite
from .params import Param, ParamSpace, from_internal, internal_bounds, make_space, project, to_internal
from .result import MAX_STEPS, NON_FINITE, OptResult, make_result

__all__ = ["DEResult", "differential_evolution", "global_space", "memetic"]


class DEResult(NamedTuple):
    """Best member and the final population."""

    opt: OptResult  # history holds the best value after every generation
    population: Array  # (P, n_free) internal coordinates
    fitness: Array  # (P,)
    n_evals: Array


def global_space(params0, specs) -> ParamSpace:
    """:func:`make_space` with ``transform="box"`` for every free parameter; both bounds are required."""
    is_leaf = lambda x: x is None or isinstance(x, Param)  # noqa: E731

    def box(spec):
        if spec is not None and spec.fixed:
            return spec
        if spec is None or spec.lower is None or spec.upper is None:
            raise ValueError("a global search needs a lower and an upper bound for every free parameter")
        return spec._replace(transform="box")

    return make_space(params0, jax.tree_util.tree_map(box, specs, is_leaf=is_leaf))


def _others(key, size):
    """Two indices per member, different from the member and from each other."""
    k1, k2 = jax.random.split(key)
    me = jnp.arange(size)
    a = jax.random.randint(k1, (size,), 1, size)
    b = jax.random.randint(k2, (size,), 1, size - 1)
    b = jnp.where(b >= a, b + 1, b)
    return (me + a) % size, (me + b) % size


def _fitness(fn, space, data, chunk_size, square):
    def one(u):
        value = fn(from_internal(space, u), data)
        value = jnp.sum(value * value) if square else value
        return jnp.where(jnp.isfinite(value), value, jnp.inf)

    if chunk_size is None:
        return jax.vmap(one)
    return lambda x: jax.lax.map(one, x, batch_size=chunk_size)


def _start(key, params0, space, pop_size, init, fitness):
    lo, hi = internal_bounds(space)
    k1, k2 = jax.random.split(key)
    x = lo + (hi - lo) * jax.random.uniform(k1, (pop_size, space.n_free), space.scale.dtype)
    x = x.at[0].set(project(space, to_internal(space, params0)))
    if init == "uniform":
        return x, fitness(x), pop_size
    if init != "qode":
        raise ValueError(f"init must be 'qode' or 'uniform', got {init!r}")
    both = jnp.concatenate([x, quasi_opposite(k2, x, lo, hi)])
    f = fitness(both)
    keep = jnp.argsort(f, stable=True)[:pop_size]
    return both[keep], f[keep], 2 * pop_size


def _generation(key, x, f, space, fitness, F, CR, strategy):
    size, p = x.shape
    k1, k2, k3, k4 = jax.random.split(key, 4)
    r1, r2 = _others(k1, size)
    if strategy == "current-to-best/1/bin":
        base = x + F * (x[jnp.argmin(f)] - x)
    elif strategy == "rand/1/bin":
        base = x[jax.random.randint(k4, (size,), 0, size)]
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    mutant = base + F * (x[r1] - x[r2])
    cross = jax.random.uniform(k2, x.shape, x.dtype) <= CR
    cross = cross.at[jnp.arange(size), jax.random.randint(k3, (size,), 0, p)].set(True)
    trial = project(space, jnp.where(cross, mutant, x))
    value = fitness(trial)
    better = value <= f
    return jnp.where(better[:, None], trial, x), jnp.where(better, value, f)


def _result(space, x, f, steps, history, evals) -> DEResult:
    i = jnp.argmin(f)
    status = jnp.where(jnp.isfinite(f[i]), MAX_STEPS, NON_FINITE)
    return DEResult(make_result(from_internal(space, x[i]), f[i], steps, status, history), x, f, jnp.asarray(evals, jnp.int32))


def differential_evolution(
    key,
    fn,
    params0,
    data=None,
    *,
    space: ParamSpace,
    pop_size: int = 64,
    generations: int = 200,
    F=0.5,
    CR=0.8,
    init: str = "qode",
    strategy: str = "current-to-best/1/bin",
    chunk_size: int | None = None,
) -> DEResult:
    """Minimise a scalar ``fn(params, data)`` inside the box of ``space`` (from :func:`global_space`).

    Pure and deterministic in ``key``. The starting point is member 0. Non-finite values never win.
    """
    fitness = _fitness(fn, space, data, chunk_size, square=False)
    k0, key = jax.random.split(key)
    x, f, evals = _start(k0, params0, space, pop_size, init, fitness)

    def body(state, k):
        x, f = _generation(k, *state, space, fitness, F, CR, strategy)
        return (x, f), jnp.min(f)

    (x, f), history = jax.lax.scan(body, (x, f), jax.random.split(key, generations))
    return _result(space, x, f, generations, history, evals + pop_size * generations)


def memetic(
    key,
    fn,
    params0,
    data=None,
    *,
    space: ParamSpace,
    polish: str = "lm",
    polish_every: int = 20,
    top_k: int = 4,
    polish_steps: int = 20,
    pop_size: int = 64,
    generations: int = 200,
    F=0.5,
    CR=0.8,
    init: str = "qode",
    strategy: str = "current-to-best/1/bin",
    chunk_size: int | None = None,
) -> DEResult:
    """Differential evolution whose ``top_k`` best members are polished every ``polish_every`` generations.

    With ``polish="lm"`` ``fn`` returns residuals and the objective is their sum of squares; with ``polish="lbfgs"`` ``fn``
    returns a scalar (needs optax). The polished members go back into the population.
    """
    if polish not in ("lm", "lbfgs"):
        raise ValueError(f"polish must be 'lm' or 'lbfgs', got {polish!r}")
    square = polish == "lm"
    fitness = _fitness(fn, space, data, chunk_size, square)
    k0, key = jax.random.split(key)
    x, f, evals = _start(k0, params0, space, pop_size, init, fitness)

    def improve(u) -> Any:
        params = from_internal(space, u)
        if square:
            out = levenberg_marquardt(fn, params, data, space=space, max_steps=polish_steps)
        else:
            from .adapters import optax_lbfgs

            out = optax_lbfgs(fn, params, data, space=space, steps=polish_steps)
        return project(space, to_internal(space, out.params)), jnp.where(jnp.isfinite(out.value), out.value, jnp.inf)

    def round_(state, keys):
        def body(state, k):
            x, f = _generation(k, *state, space, fitness, F, CR, strategy)
            return (x, f), jnp.min(f)

        (x, f), history = jax.lax.scan(body, state, keys)
        best = jnp.argsort(f, stable=True)[:top_k]
        u, value = jax.lax.map(improve, x[best])
        better = value <= f[best]
        x = x.at[best].set(jnp.where(better[:, None], u, x[best]))
        f = f.at[best].set(jnp.where(better, value, f[best]))
        return (x, f), history.at[-1].set(jnp.min(f))

    rounds = max(1, generations // polish_every)
    keys = jax.random.split(key, (rounds, polish_every))
    (x, f), history = jax.lax.scan(round_, (x, f), keys)
    evals += pop_size * rounds * polish_every + rounds * top_k * polish_steps
    return _result(space, x, f, rounds * polish_every, history.reshape(-1), evals)

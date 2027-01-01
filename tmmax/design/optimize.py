"""Local optimisation of the layer thicknesses."""

from __future__ import annotations

import warnings
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..optim import (
    OptResult,
    Param,
    levenberg_marquardt,
    make_space,
    optax_lbfgs,
    optax_minimize,
    scipy_minimize,
    to_internal,
)
from ..optim import multistart as run_starts
from ..stack import Stack
from .merits import merit, merit_loss, residual_vector
from .targets import TargetSet

__all__ = ["MultistartResult", "apply_result", "consistency_curve", "multistart", "random_starts", "refine"]

_METHODS = ("lbfgsb", "lbfgs", "adam", "lm")


class _Loss(NamedTuple):
    """``loss(params, data)`` with the static merit options; equal options share one compiled program."""

    options: tuple

    def __call__(self, params, data):
        stack, tset, free, _ = data
        return merit_loss(_place(stack, params, free), tset, **dict(self.options))


def _place(stack, params, free):
    return stack.with_thickness(jnp.where(free, params["thickness"], stack.thickness))


def _residual(params, data):
    stack, tset, free, _ = data
    return residual_vector(_place(stack, params, free), tset)


def _problem(stack, tset, free, bounds, scale, method, merit_kw):
    d = jnp.asarray(stack.thickness, jnp.result_type(float))
    free = jnp.ones(d.shape, bool) if free is None else jnp.broadcast_to(jnp.asarray(free, bool), d.shape)
    if scale is None:
        used = np.asarray(d, float)[np.asarray(free)]
        used = used[used > 0]
        scale = float(np.median(used)) if used.size else 1e-7
    lo, hi = bounds
    start = jnp.clip(d, lo, hi)
    transform = "box" if method in ("lbfgsb", "lm") else "auto"
    space = make_space({"thickness": start}, {"thickness": Param(lower=lo, upper=hi, scale=scale, transform=transform)})
    options = tuple(sorted((merit_kw or {}).items()))
    return {"thickness": start}, (stack.with_thickness(d), tset, free, None), space, _Loss(options)


def _finish(out: OptResult, stack, tset, free, merit_kw) -> OptResult:
    d = jnp.where(free, out.params["thickness"], stack.thickness)
    return out._replace(params=d, value=merit(stack.with_thickness(d), tset, **(merit_kw or {})))


def _check(method, merit_kw, x64):
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if method == "lm" and (merit_kw or {}).get("form", "rms") != "rms":
        raise ValueError("method='lm' is least squares and needs form='rms'")
    if method == "lm" and (merit_kw or {}).get("penalties"):
        raise ValueError("method='lm' cannot use penalties; take 'lbfgsb'")
    if x64 not in ("warn", "error", "ignore"):
        raise ValueError(f"x64 must be 'warn', 'error' or 'ignore', got {x64!r}")
    if method in ("lbfgsb", "lbfgs", "lm") and not jax.config.jax_enable_x64 and x64 != "ignore":
        text = "float32 stops this optimiser early; switch on jax_enable_x64 before building the stack"
        if x64 == "error":
            raise ValueError(text)
        warnings.warn(text, UserWarning, stacklevel=3)


def refine(
    stack: Stack,
    targets: TargetSet,
    *,
    method: str = "lbfgsb",
    free=None,
    bounds=(0.0, None),
    scale=None,
    merit_kw=None,
    max_steps: int = 200,
    learning_rate=0.05,
    x64: str = "warn",
) -> OptResult:
    """Improve the thicknesses of a design (host side).

    Arguments
    ---------
    method:
        ``"lbfgsb"`` (SciPy, the default), ``"lbfgs"`` and ``"adam"`` (need optax), or ``"lm"`` (least squares, good close to a minimum).
    free:
        ``(N,)`` bool, which layers may change; ``None`` means all.
    bounds:
        Limits in metres.
    scale:
        Internal unit of thickness; ``None`` takes the median layer.
    merit_kw:
        Options of :func:`merit`.

    Returns
    -------
    OptResult
        ``params`` is the thickness ``(N,)`` and ``value`` the merit. Use :func:`apply_result` to get the stack.
    """
    _check(method, merit_kw, x64)
    start, data, space, loss = _problem(stack, targets, free, bounds, scale, method, merit_kw)
    if method == "lbfgsb":
        out = scipy_minimize(loss, start, data, space=space, first_step=0.2, options={"maxiter": max_steps, "ftol": 1e-15, "gtol": 1e-10})
    else:
        out = _solve(start, data, space, loss, method, max_steps, learning_rate)
    return _finish(out, data[0], targets, data[2], merit_kw)


@partial(jax.jit, static_argnames=("loss", "method", "max_steps"))
def _solve(start, data, space, loss, method, max_steps, learning_rate):
    if method == "adam":
        return optax_minimize(loss, start, data, space=space, steps=max_steps, learning_rate=learning_rate)
    if method == "lbfgs":
        return optax_lbfgs(loss, start, data, space=space, steps=max_steps)
    return levenberg_marquardt(_residual, start, data, space=space, max_steps=max_steps)


def apply_result(stack: Stack, result: OptResult) -> Stack:
    """The stack with the optimised thicknesses. Pure."""
    return stack.with_thickness(result.params)


class MultistartResult(NamedTuple):
    """``best`` holds the ``top_k`` best results on a leading axis."""

    best: OptResult
    merits: Array  # (n_starts,)
    thickness: Array  # (n_starts, N)
    converged: Array  # (n_starts,)


def random_starts(key, stack: Stack, n: int, *, free=None, bounds, scheme: str = "uniform", jitter=0.1) -> Stack:
    """``n`` start designs with thicknesses ``(n, N)``. Pure.

    ``scheme``: ``"uniform"`` in the bounds, ``"qode"`` adds the quasi-opposite point of every draw, ``"jitter"`` changes the given design by a relative
    noise of size ``jitter``. Fixed layers keep their thickness.
    """
    d = jnp.asarray(stack.thickness)
    lo, hi = bounds
    if scheme == "jitter":
        x = d * (1 + jitter * jax.random.normal(key, (n, d.shape[0]), d.dtype))
        x = jnp.clip(x, lo, hi)
    elif scheme in ("uniform", "qode"):
        if hi is None:
            raise ValueError("random starts need an upper bound: bounds=(low, high) in metres")
        k1, k2 = jax.random.split(key)
        x = jax.random.uniform(k1, (n, d.shape[0]), d.dtype, lo, hi)
        if scheme == "qode":
            half = (n + 1) // 2
            middle, mirror = (lo + hi) / 2, lo + hi - x[:half]
            other = middle + (mirror - middle) * jax.random.uniform(k2, mirror.shape, d.dtype)
            x = jnp.concatenate([x[:half], other])[:n]
    else:
        raise ValueError(f"scheme must be 'uniform', 'qode' or 'jitter', got {scheme!r}")
    keep = jnp.ones(d.shape, bool) if free is None else jnp.asarray(free, bool)
    return stack.with_thickness(jnp.where(keep, x, d))


@partial(jax.jit, static_argnames=("loss", "method", "max_steps", "chunk_size"))
def _solve_many(starts, data, space, loss, method, max_steps, learning_rate, chunk_size):
    u0s = jax.vmap(lambda d: to_internal(space, {"thickness": d}))(starts)
    if method == "adam":
        solver = lambda fn, p, d, *, space: optax_minimize(fn, p, d, space=space, steps=max_steps, learning_rate=learning_rate)  # noqa: E731
        return run_starts(solver, loss, u0s, data, space=space, chunk_size=chunk_size).all
    if method == "lbfgs":
        solver = lambda fn, p, d, *, space: optax_lbfgs(fn, p, d, space=space, steps=max_steps)  # noqa: E731
        return run_starts(solver, loss, u0s, data, space=space, chunk_size=chunk_size).all
    return run_starts(levenberg_marquardt, _residual, u0s, data, space=space, chunk_size=chunk_size, max_steps=max_steps).all


def multistart(
    key,
    stack: Stack,
    targets: TargetSet,
    *,
    n_starts: int = 64,
    top_k: int = 8,
    chunk_size: int | None = 16,
    bounds,
    free=None,
    scheme="uniform",
    starts: Stack | None = None,
    method: str = "lm",
    merit_kw=None,
    max_steps: int = 100,
    learning_rate=0.05,
    scale=None,
    x64: str = "warn",
) -> MultistartResult:
    """Refine many starts and keep the best (host side; the work is one compiled call, except for ``"lbfgsb"``).

    A design problem has many local minima. :func:`consistency_curve` of the result shows if the lowest one was found often.
    """
    _check(method, merit_kw, x64)
    if top_k > n_starts:
        raise ValueError(f"top_k={top_k} is larger than n_starts={n_starts}")
    batch = random_starts(key, stack, n_starts, free=free, bounds=bounds, scheme=scheme) if starts is None else starts
    _, data, space, loss = _problem(stack, targets, free, bounds, scale, method, merit_kw)
    if method == "lbfgsb":
        rows = [
            refine(stack.with_thickness(d), targets, free=free, bounds=bounds, scale=scale, merit_kw=merit_kw, max_steps=max_steps, x64="ignore")
            for d in batch.thickness
        ]
        every = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *rows)
    else:
        out = _solve_many(batch.thickness, data, space, loss, method, max_steps, learning_rate, chunk_size)
        d = jnp.where(data[2], out.params["thickness"], stack.thickness)
        value = jax.lax.map(lambda x: merit(stack.with_thickness(x), targets, **(merit_kw or {})), d, batch_size=chunk_size)
        every = out._replace(params=d, value=value)
    merits = jnp.where(jnp.isfinite(every.value), every.value, jnp.inf)
    order = jnp.argsort(merits, stable=True)[:top_k]
    return MultistartResult(jax.tree_util.tree_map(lambda x: x[order], every), merits, every.params, every.converged)


def consistency_curve(merits) -> Array:
    """Merits from best to worst. A flat start of the curve means that several runs found the same minimum."""
    return jnp.sort(jnp.asarray(merits))

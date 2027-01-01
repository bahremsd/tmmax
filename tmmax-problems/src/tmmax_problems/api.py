"""Pure functions on a problem. Parameters ``x (N,)`` run from 0 to 1."""

from __future__ import annotations

import json
from importlib import resources

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .types import BenchmarkProblem, ReferenceSolution

__all__ = ["init_params", "loss", "metrics", "random_losses", "references", "regret", "to_params", "to_thickness", "validate_problem"]


def init_params(problem: BenchmarkProblem, key) -> Array:
    """A random start, uniform in the unit cube."""
    return jax.random.uniform(key, (problem.n_params,), problem.lower.dtype)


def to_thickness(problem: BenchmarkProblem, x) -> Array:
    return problem.lower + jnp.clip(x, 0, 1) * (problem.upper - problem.lower)


def to_params(problem: BenchmarkProblem, thickness) -> Array:
    return (jnp.asarray(thickness) - problem.lower) / (problem.upper - problem.lower)


def loss(x, problem: BenchmarkProblem) -> Array:
    """The number to minimize. ``jit``, ``grad`` and ``vmap`` work; ``problem`` is a pytree."""
    return problem.fn(problem.template.with_thickness(to_thickness(problem, x)), problem.data)[0]


def metrics(x, problem: BenchmarkProblem) -> dict:
    value, details = problem.fn(problem.template.with_thickness(to_thickness(problem, x)), problem.data)
    return {"loss": value, **details}


def random_losses(problem: BenchmarkProblem, key, n: int = 100) -> Array:
    return jax.lax.map(lambda k: loss(init_params(problem, k), problem), jax.random.split(key, n))


def references(name: str) -> tuple[ReferenceSolution, ...]:
    """Stored solutions (host side)."""
    path = resources.files("tmmax_problems") / "reference" / f"{name}.json"
    return tuple(
        ReferenceSolution(r["kind"], np.array(r["thickness_m"]), r["loss"], r["source"])
        for r in json.loads(path.read_text(encoding="utf-8"))["solutions"]
    )


def regret(value, problem: BenchmarkProblem, *, median_random: float) -> Array:
    """0 for the best known solution and 1 for a typical random coating; negative for a new record."""
    best = min(r.loss for r in references(problem.name))
    return (value - best) / (median_random - best)


def validate_problem(problem: BenchmarkProblem) -> None:
    """Raise ``ValueError`` for inconsistent shapes or limits (host side)."""
    n = problem.n_params
    if problem.lower.shape != (n,) or problem.upper.shape != (n,):
        raise ValueError(f"{problem.name}: limits must have the shape ({n},)")
    if not (np.asarray(problem.lower) >= 0).all() or not (np.asarray(problem.upper) > np.asarray(problem.lower)).all():
        raise ValueError(f"{problem.name}: limits must be 0 <= lower < upper")

"""Designs that stay good after production errors."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..manufacturing import error_covariance, monte_carlo, second_order_mean_shift
from ..optim import OptResult, Param, make_space, scipy_minimize
from ..stack import Stack
from .merits import merit
from .targets import TargetSet

__all__ = ["MeritStats", "RobustResult", "expected_merit", "robust_merit", "robust_refine"]

_RISKS = ("mean", "mean_std", "cvar", "second_order")


class MeritStats(NamedTuple):
    """Merit over simulated parts."""

    nominal: Array
    mean: Array
    std: Array
    sem: Array
    q90: Array  # 90 % of the parts are better than this
    n_samples: Array


class RobustResult(NamedTuple):
    """``validation`` uses fresh random parts that the optimiser never saw."""

    stack: Stack
    value: Array
    nominal: Array
    validation: MeritStats
    last: OptResult


class _Merit(NamedTuple):
    options: tuple

    def __call__(self, d, data):
        stack, tset = data
        return merit(stack.with_thickness(d), tset, **dict(self.options))


def _options(merit_kw):
    return tuple(sorted((merit_kw or {}).items()))


def expected_merit(stack: Stack, tset: TargetSet, error_model, key, *, n_samples: int = 1024, batch_size=256, merit_kw=None) -> MeritStats:
    """Statistics of the merit for an error model of ``tmmax.manufacturing``."""
    out = monte_carlo(
        _Merit(_options(merit_kw)),
        stack.thickness,
        error_model,
        key,
        n_samples=n_samples,
        batch_size=batch_size,
        data=(stack, tset),
        material_ids=stack.layout[1:-1],
        quantiles=(0.9,),
    )
    return MeritStats(out.nominal, out.mean, out.std, out.sem, out.quantiles[0], out.n_samples)


def robust_merit(
    stack: Stack,
    tset: TargetSet,
    error_model,
    key=None,
    *,
    risk="mean_std",
    lam=1.0,
    alpha=0.9,
    n_samples: int = 32,
    batch_size=32,
    merit_kw=None,
) -> Array:
    """One number for a design under production errors. Pure and differentiable; keep ``key`` fixed during an optimisation.

    ``risk``: ``"mean"``; ``"mean_std"`` = mean + ``lam`` standard deviations; ``"cvar"`` = mean of the worst ``1 - alpha`` of the parts;
    ``"second_order"`` = nominal + half the trace of Hessian times covariance, without random numbers, for small errors.
    """
    if risk not in _RISKS:
        raise ValueError(f"risk must be one of {_RISKS}, got {risk!r}")
    f, data, ids = _Merit(_options(merit_kw)), (stack, tset), stack.layout[1:-1]
    if risk == "second_order":
        shift = second_order_mean_shift(f, stack.thickness, covariance=error_covariance(error_model, stack.thickness, ids), data=data)
        return f(stack.thickness, data) + shift
    out = monte_carlo(
        f,
        stack.thickness,
        error_model,
        key,
        n_samples=n_samples,
        batch_size=batch_size,
        data=data,
        material_ids=ids,
        quantiles=None,
        return_samples=risk == "cvar",
    )
    if risk == "mean":
        return out.mean
    if risk == "mean_std":
        return out.mean + lam * out.std
    worst = max(1, int(np.ceil((1 - alpha) * n_samples)))
    return jnp.mean(jax.lax.top_k(out.samples, worst)[0])


class _RobustLoss(NamedTuple):
    risk: str
    n_samples: int
    alpha: float
    options: tuple

    def __call__(self, params, data):
        stack, tset, free, model, key, lam = data
        s = stack.with_thickness(jnp.where(free, params["thickness"], stack.thickness))
        return robust_merit(s, tset, model, key, risk=self.risk, lam=lam, alpha=self.alpha, n_samples=self.n_samples, merit_kw=dict(self.options))


def robust_refine(
    stack: Stack,
    tset: TargetSet,
    error_model,
    key,
    *,
    risk="mean_std",
    lam=1.0,
    alpha=0.9,
    n_samples: int = 32,
    n_rounds: int = 5,
    steps_per_round: int = 30,
    n_validate: int = 4096,
    free=None,
    bounds=(0.0, None),
    merit_kw=None,
) -> RobustResult:
    """Minimise :func:`robust_merit` (host side, L-BFGS-B).

    Every round uses a new set of ``n_samples`` errors, fixed within the round; that keeps the function smooth for the optimiser and avoids a design
    that fits one set. Start from a design that is already refined.
    """
    d = jnp.asarray(stack.thickness, float)
    free = jnp.ones(d.shape, bool) if free is None else jnp.asarray(free, bool)
    lo, hi = bounds
    scale = float(np.median(np.asarray(d)[np.asarray(d) > 0]))
    loss = _RobustLoss(risk, n_samples, alpha, _options(merit_kw))
    k_opt, k_val = jax.random.split(key)
    out, params = None, {"thickness": jnp.clip(d, lo, hi)}
    space = make_space(params, {"thickness": Param(lower=lo, upper=hi, scale=scale, transform="box")})
    for i in range(1 if risk == "second_order" else n_rounds):
        data = (stack.with_thickness(d), tset, free, error_model, jax.random.fold_in(k_opt, i), lam)
        out = scipy_minimize(loss, params, data, space=space, first_step=0.1, options={"maxiter": steps_per_round})
        params = out.params
    final = stack.with_thickness(jnp.where(free, params["thickness"], d))
    check = expected_merit(final, tset, error_model, k_val, n_samples=n_validate, merit_kw=merit_kw)
    return RobustResult(final, out.value, check.nominal, check, out)

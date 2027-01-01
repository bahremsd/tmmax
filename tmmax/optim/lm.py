"""A small Levenberg-Marquardt solver in pure JAX, with covariance."""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .params import (
    ParamSpace,
    from_internal,
    internal_bounds,
    make_space,
    physical_jacobian,
    project,
    to_internal,
)
from .result import CONVERGED, MAX_STEPS, NON_FINITE, NOT_RUN, STALLED, OptResult, make_result

__all__ = ["Covariance", "confidence_interval", "covariance", "levenberg_marquardt", "lm_fit"]


class Covariance(NamedTuple):
    """Uncertainty of a least-squares fit. ``p`` free variables, ``E`` parameter elements."""

    cov_u: Array  # (p, p) internal variables
    cov_x: Array  # (E, E) physical parameters (delta method)
    se_x: Array  # (E,) standard errors
    corr_x: Array  # (E, E) correlations; 0 for fixed elements
    s2: Array  # sum of squares / degrees of freedom
    dof: Array  # int32
    rank: Array  # int32, numerical rank of the Jacobian
    cond: Array  # condition number of the Jacobian


class _State(NamedTuple):
    u: Array
    r: Array
    J: Array
    cost: Array
    lam: Array
    nu: Array
    scale: Array
    step: Array
    status: Array
    history: Array


def _damped_step(J, r, lam, scale, free):
    """Solve ``min |J du + r|^2 + lam |scale du|^2`` by QR for the variables that are not held at a bound."""
    J = J * free
    A = jnp.concatenate([J, jnp.diag(jnp.sqrt(lam) * scale + (1 - free))])
    Q, R = jnp.linalg.qr(A)
    rhs = -Q[: r.shape[0]].T @ r
    return jax.scipy.linalg.solve_triangular(R, rhs) * free


def levenberg_marquardt(
    fn: Callable,
    params0,
    data=None,
    *,
    space: ParamSpace | None = None,
    max_steps: int = 100,
    ftol=1e-10,
    xtol=1e-10,
    gtol=1e-10,
    lambda0=1e-3,
    lambda_max=1e12,
    rho_min=1e-4,
    record_history: bool = False,
) -> OptResult:
    """Minimise ``sum(fn(params, data)**2)``. ``fn`` returns real residuals ``(m,)`` with the weights inside.

    Pure; works under ``jit`` (static ``fn``, ``max_steps``, ``record_history``), ``vmap`` and ``lax.map``. ``space`` comes from
    :func:`make_space`; ``None`` builds a free space from ``params0`` and is allowed only outside ``jit``. Variables with
    ``transform="box"`` can end exactly on a bound. Tolerances below the precision of the dtype are raised to it. Fit in
    float64 when you can: the finite precision of float32 limits the parameters to about 3 digits.
    """
    if space is None:
        space = make_space(params0)
    residual = lambda u: jnp.ravel(fn(from_internal(space, u), data))  # noqa: E731
    jacobian = jax.jacfwd(residual)
    u0 = project(space, to_internal(space, params0))
    lo, hi = (b.astype(u0.dtype) for b in internal_bounds(space))
    r0 = residual(u0)
    floor = 10 * jnp.finfo(r0.dtype).eps
    ftol, xtol, gtol = (jnp.maximum(t, floor) for t in (ftol, xtol, gtol))
    J0 = jacobian(u0)
    cost0 = jnp.sum(r0 * r0)
    ok = jnp.isfinite(cost0) & jnp.all(jnp.isfinite(J0))
    history = jnp.full(max_steps if record_history else 0, jnp.nan, cost0.dtype)

    def column_scale(J, old):
        return jnp.maximum(old, jnp.sqrt(jnp.sum(J * J, axis=0)))

    start = _State(
        u0,
        r0,
        J0,
        cost0,
        jnp.asarray(lambda0, cost0.dtype),
        jnp.asarray(2.0, cost0.dtype),
        jnp.maximum(column_scale(J0, 0.0), jnp.finfo(J0.dtype).tiny ** 0.25),
        jnp.asarray(0, jnp.int32),
        jnp.where(ok, NOT_RUN, NON_FINITE).astype(jnp.int32),
        history,
    )

    def body(s: _State) -> _State:
        g = s.J.T @ s.r
        free = ~(((s.u <= lo) & (g > 0)) | ((s.u >= hi) & (g < 0)))
        cosines = jnp.abs(g) / jnp.maximum(s.scale * jnp.sqrt(s.cost), jnp.finfo(g.dtype).tiny)
        flat = (s.cost == 0) | (jnp.max(jnp.where(free, cosines, 0), initial=0) <= gtol)

        du = _damped_step(s.J, s.r, s.lam, s.scale, free.astype(s.u.dtype))
        u = project(space, s.u + du)
        du = u - s.u
        r = residual(u)
        cost = jnp.sum(r * r)
        linear = s.r + s.J @ du
        predicted = s.cost - jnp.sum(linear * linear)
        gain = s.cost - cost
        rho = gain / jnp.where(predicted > 0, predicted, 1)
        accept = jnp.isfinite(cost) & (gain >= 0) & (rho > rho_min)
        small_step = jnp.linalg.norm(s.scale * du) <= xtol * (jnp.linalg.norm(s.scale * s.u) + xtol)
        small_gain = (jnp.abs(gain) <= ftol * s.cost) & (predicted <= ftol * s.cost) & jnp.isfinite(cost)

        shrink = jnp.maximum(1 / 3, 1 - (2 * rho - 1) ** 3)
        lam = jnp.where(accept, s.lam * shrink, s.lam * s.nu)
        nu = jnp.where(accept, 2.0, 2 * s.nu)
        step = s.step + 1
        status = jnp.select(
            [flat, small_gain | small_step, lam > lambda_max, step >= max_steps],
            [CONVERGED, CONVERGED, STALLED, MAX_STEPS],
            NOT_RUN,
        ).astype(jnp.int32)
        take = accept & ~flat
        u, r, cost = (jnp.where(take, a, b) for a, b in ((u, s.u), (r, s.r), (cost, s.cost)))
        J = jax.lax.cond(take, jacobian, lambda _: s.J, u)
        good = jnp.all(jnp.isfinite(J))
        status = jnp.where(good, status, NON_FINITE).astype(jnp.int32)
        hist = s.history.at[s.step].set(cost) if record_history else s.history
        return _State(u, r, jnp.where(good, J, s.J), cost, lam, nu, column_scale(J, s.scale), step, status, hist)

    s = jax.lax.while_loop(lambda s: s.status == NOT_RUN, body, start)
    return make_result(from_internal(space, s.u), s.cost, s.step, s.status, s.history)


def covariance(fn, params, data=None, *, space: ParamSpace, absolute_sigma: bool = False, rcond=None) -> Covariance:
    """Covariance at the optimum from the Jacobian of ``fn`` (pseudo-inverse, so rank loss does not raise).

    ``absolute_sigma=False`` scales it with the reduced chi-square, as ``scipy.optimize.curve_fit`` does.
    """
    u = to_internal(space, params)
    residual = lambda v: jnp.ravel(fn(from_internal(space, v), data))  # noqa: E731
    r, J = residual(u), jax.jacfwd(residual)(u)
    m, p = J.shape
    norm = jnp.sqrt(jnp.sum(J * J, axis=0))
    norm = jnp.where(norm > 0, norm, 1)
    _, sv, Vt = jnp.linalg.svd(J / norm, full_matrices=False)
    cut = (max(m, p) * jnp.finfo(J.dtype).eps if rcond is None else rcond) * sv[0]
    keep = sv > cut
    half = Vt.T * jnp.where(keep, 1 / jnp.where(keep, sv, 1), 0) / norm[:, None]
    dof = m - p
    s2 = jnp.sum(r * r) / max(dof, 1)
    cov_u = half @ half.T * (1.0 if absolute_sigma else s2)
    P = physical_jacobian(space, u)
    cov_x = P @ cov_u @ P.T
    se = jnp.sqrt(jnp.maximum(jnp.diag(cov_x), 0))
    safe = jnp.where(se > 0, se, 1)
    corr = cov_x / safe[:, None] / safe[None, :]
    return Covariance(
        cov_u,
        cov_x,
        se,
        corr,
        s2,
        jnp.asarray(dof, jnp.int32),
        jnp.sum(keep).astype(jnp.int32),
        sv[0] / jnp.maximum(sv[-1], jnp.finfo(sv.dtype).tiny),
    )


def confidence_interval(x, cov: Covariance, level: float = 0.90) -> tuple[Array, Array]:
    """Two-sided interval of every physical parameter from the Student t distribution (host side)."""
    from scipy.stats import t

    width = float(t.ppf(0.5 + level / 2, max(int(jnp.max(cov.dof)), 1))) * cov.se_x
    return x - width, x + width


@partial(jax.jit, static_argnames=("fn", "options", "absolute_sigma"))
def _run(fn, params0, data, space, options, absolute_sigma):
    result = levenberg_marquardt(fn, params0, data, space=space, **dict(options))
    return result, covariance(fn, result.params, data, space=space, absolute_sigma=absolute_sigma)


def lm_fit(fn, params0, data=None, specs=None, *, absolute_sigma: bool = False, **options):
    """Edge helper: build the space, compile, fit and return ``(OptResult, Covariance)``."""
    space = specs if isinstance(specs, ParamSpace) else make_space(params0, specs)
    params0 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, space.scale.dtype), params0)
    return _run(fn, params0, data, space, tuple(sorted(options.items())), absolute_sigma)

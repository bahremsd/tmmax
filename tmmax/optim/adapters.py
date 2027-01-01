"""Optional adapters to other optimisers. None of them is a dependency of tmmax.

Every adapter minimises over the internal variables of a :class:`ParamSpace` and returns the same ``OptResult``.
"""

from __future__ import annotations

import importlib
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .params import ParamSpace, from_internal, internal_bounds, project, to_internal
from .result import CONVERGED, MAX_STEPS, NON_FINITE, STALLED, OptResult, make_result

__all__ = [
    "evosax_minimize",
    "optax_lbfgs",
    "optax_minimize",
    "optimistix_least_squares",
    "scipy_least_squares",
    "scipy_minimize",
]


def _require(name: str, install: str):
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise ImportError(f"this adapter needs {name!r}: pip install {install}") from error


def _objective(loss, space, data):
    return lambda u: loss(from_internal(space, u), data)


def _scan(step, state, steps, space, loss_of, record_history):
    """Run ``steps`` updates and keep the best point seen."""
    u0 = state[0]
    first = loss_of(u0)

    def body(carry, _):
        state, best_u, best = carry
        state, value, u_eval = step(state)
        better = value < best
        best_u, best = jnp.where(better, u_eval, best_u), jnp.where(better, value, best)
        return (state, best_u, best), value

    (state, best_u, best), history = jax.lax.scan(body, (state, u0, first), None, length=steps)
    last = loss_of(state[0])
    best_u, best = jnp.where(last < best, state[0], best_u), jnp.minimum(last, best)
    status = jnp.where(jnp.isfinite(first) & jnp.isfinite(last), MAX_STEPS, NON_FINITE)
    return make_result(from_internal(space, best_u), best, steps, status, history if record_history else None)


def optax_minimize(
    loss,
    params0,
    data=None,
    *,
    space: ParamSpace,
    optimizer=None,
    steps: int = 500,
    learning_rate=1e-2,
    record_history: bool = False,
) -> OptResult:
    """A fixed number of steps of any optax optimiser (Adam by default). Pure: ``jit`` and ``vmap`` work.

    The best point seen is returned; the status is ``MAX_STEPS`` because there is no stopping rule.
    """
    optax = _require("optax", "optax")
    optimizer = optax.adam(learning_rate) if optimizer is None else optimizer
    f = _objective(loss, space, data)
    u0 = project(space, to_internal(space, params0))

    def step(state):
        u, opt = state
        value, grad = jax.value_and_grad(f)(u)
        updates, opt = optimizer.update(grad, opt, u)
        return (project(space, optax.apply_updates(u, updates)), opt), value, u

    return _scan(step, (u0, optimizer.init(u0)), steps, space, f, record_history)


def optax_lbfgs(loss, params0, data=None, *, space: ParamSpace, steps: int = 100, memory_size: int = 10, record_history=False) -> OptResult:
    """Limited-memory BFGS with a zoom line search from optax. Pure."""
    optax = _require("optax", "optax")
    f = _objective(loss, space, data)
    optimizer = optax.lbfgs(memory_size=memory_size)
    value_and_grad = optax.value_and_grad_from_state(f)
    u0 = project(space, to_internal(space, params0))

    def step(state):
        u, opt = state
        value, grad = value_and_grad(u, state=opt)
        updates, opt = optimizer.update(grad, opt, u, value=value, grad=grad, value_fn=f)
        return (project(space, optax.apply_updates(u, updates)), opt), value, u

    return _scan(step, (u0, optimizer.init(u0)), steps, space, f, record_history)


@partial(jax.jit, static_argnames="loss")
def _value_and_grad(loss, u, space, data):
    return jax.value_and_grad(_objective(loss, space, data))(u)


@partial(jax.jit, static_argnames=("fn", "jacobian"))
def _residuals(fn, u, space, data, jacobian):
    f = lambda u: jnp.ravel(fn(from_internal(space, u), data))  # noqa: E731
    return jax.jacfwd(f)(u) if jacobian else f(u)


def _host(fn, *args):
    """A compiled function of ``u`` for SciPy; ``fn`` compiles once per problem structure, not once per call."""
    return lambda u: jax.tree_util.tree_map(lambda x: np.asarray(x, float), fn(jnp.asarray(u), *args))


def scipy_minimize(loss, params0, data=None, *, space: ParamSpace, method="L-BFGS-B", bounds="auto", options=None, first_step=None) -> OptResult:
    """``scipy.optimize.minimize`` with JAX gradients. Host loop, not jittable. Use float64.

    ``first_step`` limits the first step to about this size in internal units, by scaling the loss. With two bounds per variable L-BFGS-B
    otherwise starts with a step as large as the gradient and can jump over the nearest minimum.
    """
    optimize = _require("scipy.optimize", "scipy")
    f = partial(_value_and_grad, loss)
    u0 = project(space, to_internal(space, params0))
    if isinstance(bounds, str):
        lo, hi = (np.asarray(b, float) for b in internal_bounds(space))
        bounds = optimize.Bounds(lo, hi) if np.isfinite(lo).any() or np.isfinite(hi).any() else None
    call, factor = _host(f, space, data), 1.0
    if first_step is not None:
        steepest = np.abs(call(np.asarray(u0, float))[1]).max(initial=0)
        factor = first_step / steepest if np.isfinite(steepest) and steepest > first_step else 1.0
    scaled = lambda u: tuple(factor * x for x in call(u))  # noqa: E731
    out = optimize.minimize(scaled, np.asarray(u0, float), jac=True, method=method, bounds=bounds, options=options)
    status = CONVERGED if out.success else MAX_STEPS if out.status == 1 else STALLED
    status = status if np.isfinite(out.fun) else NON_FINITE
    return make_result(from_internal(space, jnp.asarray(out.x, u0.dtype)), jnp.asarray(out.fun / factor, u0.dtype), out.nit, status)


def scipy_least_squares(fn, params0, data=None, *, space: ParamSpace, method="trf", **kw) -> OptResult:
    """``scipy.optimize.least_squares`` with the JAX Jacobian. Host loop, not jittable."""
    optimize = _require("scipy.optimize", "scipy")
    f = partial(_residuals, fn)
    u0 = project(space, to_internal(space, params0))
    lo, hi = (np.asarray(b, float) for b in internal_bounds(space))
    if method != "lm":
        kw.setdefault("bounds", (lo, hi))
    out = optimize.least_squares(_host(f, space, data, False), np.asarray(u0, float), jac=_host(f, space, data, True), method=method, **kw)
    status = CONVERGED if out.status > 0 else MAX_STEPS if out.status == 0 else STALLED
    return make_result(from_internal(space, jnp.asarray(out.x, u0.dtype)), jnp.asarray(2 * out.cost, u0.dtype), out.nfev, status)


def optimistix_least_squares(fn, params0, data=None, *, space: ParamSpace, rtol=1e-8, atol=1e-8, max_steps: int = 100) -> OptResult:
    """Levenberg-Marquardt of optimistix. Pure. ``box`` bounds are only clipped at the end."""
    optx = _require("optimistix", "optimistix")
    f = lambda u, _: jnp.ravel(fn(from_internal(space, u), data))  # noqa: E731
    u0 = project(space, to_internal(space, params0))
    out = optx.least_squares(f, optx.LevenbergMarquardt(rtol=rtol, atol=atol), u0, max_steps=max_steps, throw=False)
    u = project(space, out.value)
    r = f(u, None)
    value = jnp.sum(r * r)
    steps = out.stats["num_steps"]
    status = jnp.where(out.result == optx.RESULTS.successful, CONVERGED, jnp.where(steps >= max_steps, MAX_STEPS, STALLED))
    return make_result(from_internal(space, u), value, steps, jnp.where(jnp.isfinite(value), status, NON_FINITE))


def evosax_minimize(key, loss, params0, data=None, *, space: ParamSpace, strategy="CMA_ES", popsize: int = 64, generations: int = 200) -> OptResult:
    """A population-based strategy of evosax by name. Pure."""
    evosax = _require("evosax.algorithms", "evosax")
    f = _objective(loss, space, data)
    u0 = project(space, to_internal(space, params0))
    algorithm = getattr(evosax, strategy)(population_size=popsize, solution=u0)
    params = algorithm.default_params
    k0, key = jax.random.split(key)
    distribution = hasattr(algorithm, "get_mean")
    start = u0 if distribution else u0 + jax.random.normal(k0, (popsize, u0.size), u0.dtype)
    fitness = lambda x: jax.vmap(lambda u: f(project(space, u)))(x)  # noqa: E731
    state = algorithm.init(k0, start, params) if distribution else algorithm.init(k0, start, fitness(start), params)

    def step(carry, key):
        state, best_u, best = carry
        k1, k2 = jax.random.split(key)
        population, state = algorithm.ask(k1, state, params)
        value = fitness(population)
        value = jnp.where(jnp.isfinite(value), value, jnp.finfo(value.dtype).max)
        state, _ = algorithm.tell(k2, population, value, state, params)
        i = jnp.argmin(value)
        better = value[i] < best
        carry = state, jnp.where(better, project(space, population[i]), best_u), jnp.where(better, value[i], best)
        return carry, carry[2]

    (_, u, value), history = jax.lax.scan(step, (state, u0, f(u0)), jax.random.split(key, generations))
    status = jnp.where(jnp.isfinite(value), MAX_STEPS, NON_FINITE)
    return make_result(from_internal(space, u), value, generations, status, history)

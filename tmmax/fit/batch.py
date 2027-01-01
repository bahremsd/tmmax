"""Many fits in one call: wafer maps and growth monitoring."""

from __future__ import annotations

from functools import partial

import jax
from jax import lax

from ..optim import CONVERGED, Covariance, OptResult, covariance, levenberg_marquardt, make_space
from ..optim.params import ParamSpace

__all__ = ["fit_batch", "fit_sequence"]


def _space(params0, specs):
    return specs if isinstance(specs, ParamSpace) else make_space(params0, specs)


def _single(residual_fn, shared, space, absolute_sigma, options):
    def fn(params, site):
        return residual_fn(params, site[0], site[1])

    def run(params0, data):
        opt = levenberg_marquardt(fn, params0, (data, shared), space=space, **dict(options))
        cov = covariance(fn, opt.params, (data, shared), space=space, absolute_sigma=absolute_sigma)
        return (opt if opt.history.size else opt._replace(history=None)), cov  # lax.map cannot batch empty arrays

    return run


@partial(jax.jit, static_argnames=("residual_fn", "per_site", "chunk_size", "absolute_sigma", "options"))
def _batch(residual_fn, params0, data, shared, space, per_site, chunk_size, absolute_sigma, options):
    run = _single(residual_fn, shared, space, absolute_sigma, options)
    if per_site:
        return lax.map(lambda x: run(*x), (params0, data), batch_size=chunk_size)
    return lax.map(lambda x: run(params0, x), data, batch_size=chunk_size)


def fit_batch(
    residual_fn, params0, data, *, specs=None, shared=None, params_axis=None, chunk_size=64, absolute_sigma=False, **options
) -> tuple[OptResult, Covariance]:
    """Independent fits, one per site.

    Arguments
    ---------
    residual_fn:
        ``residual_fn(params, site_data, shared) -> (n_res,)``, a module-level function.
    params0:
        One start for all sites, or with ``params_axis=0`` a start per site.
    data:
        A pytree whose leaves have a leading site axis.
    shared:
        Arrays common to all sites, such as the wavelength grid or the stack.
    chunk_size:
        Sites solved together. A chunk runs until its slowest site stops; ``None`` solves one after the other.

    Every leaf of both results has a leading site axis. A failed site has ``converged=False`` and does not touch the others.
    """
    start = jax.tree_util.tree_map(lambda x: x[0], params0) if params_axis == 0 else params0
    opt, cov = _batch(
        residual_fn, params0, data, shared, _space(start, specs), params_axis == 0, chunk_size, absolute_sigma, tuple(sorted(options.items()))
    )
    return opt, cov


@partial(jax.jit, static_argnames=("residual_fn", "reset_if_failed", "absolute_sigma", "options"))
def _sequence(residual_fn, params0, data, shared, space, reset_if_failed, absolute_sigma, options):
    run = _single(residual_fn, shared, space, absolute_sigma, options)

    def step(params, row):
        opt, cov = run(params, row)
        ok = (opt.status == CONVERGED) if reset_if_failed else True
        carry = jax.tree_util.tree_map(lambda new, first: jax.numpy.where(ok, new, first), opt.params, params0)
        return carry, (opt, cov)

    return lax.scan(step, params0, data)[1]


def fit_sequence(
    residual_fn, params0, data_seq, *, specs=None, shared=None, reset_if_failed=False, absolute_sigma=False, **options
) -> tuple[OptResult, Covariance]:
    """Fits along time: every step starts from the result before. Arguments as in :func:`fit_batch`.

    ``reset_if_failed`` starts from ``params0`` again after a step that did not converge.
    """
    space = _space(params0, specs)
    params0 = jax.tree_util.tree_map(lambda x: jax.numpy.asarray(x, space.scale.dtype), params0)
    return _sequence(residual_fn, params0, data_seq, shared, space, reset_if_failed, absolute_sigma, tuple(sorted(options.items())))

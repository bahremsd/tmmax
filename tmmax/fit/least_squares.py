"""The fit call."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..optim import (
    covariance,
    grid_scan,
    levenberg_marquardt,
    lm_fit,
    make_space,
    multistart,
    scipy_least_squares,
)
from .model import FitModel, bind, residual
from .types import FitResult

__all__ = ["least_squares"]


def element_names(params) -> tuple[str, ...]:
    """One name per element, in the order of the covariance matrix."""
    names = []
    for name in sorted(params):
        shape = np.shape(params[name])
        names += [name] if not shape else [f"{name}[{','.join(map(str, i))}]" for i in np.ndindex(*shape)]
    return tuple(names)


@partial(jax.jit, static_argnames=("fn", "top_k", "options"))
def _scan_fit(fn, params0, grids, problem, space, top_k, options):
    starts = grid_scan(fn, params0, grids, problem, space=space, top_k=top_k).u
    return multistart(levenberg_marquardt, fn, starts, problem, space=space, **dict(options)).best


def solve(fn, start, specs, problem, *, backend="lm", scan=None, top_k=4, absolute_sigma=False, **kw):
    """Shared by single and joint fits: ``(OptResult, Covariance, ParamSpace)``."""
    space = make_space(start, specs)
    if backend not in ("lm", "scipy"):
        raise ValueError(f"backend must be 'lm' or 'scipy', got {backend!r}")
    if scan:
        grids = {name: jnp.asarray(values, float) for name, values in scan.items()}
        top_k = min(top_k, int(np.prod([v.size for v in grids.values()])))
        start = _scan_fit(fn, start, grids, problem, space, top_k, tuple(sorted(kw.items())) if backend == "lm" else ()).params
    if backend == "scipy":
        opt = scipy_least_squares(fn, start, problem, space=space, **kw)
        return opt, covariance(fn, opt.params, problem, space=space, absolute_sigma=absolute_sigma), space
    opt, cov = lm_fit(fn, start, problem, space, absolute_sigma=absolute_sigma, **kw)
    return opt, cov, space


def least_squares(
    model: FitModel,
    data,
    *,
    backend: str = "lm",
    scan: dict | None = None,
    top_k: int = 4,
    absolute_sigma: bool = False,
    **kw,
) -> FitResult:
    """Fit a model to one measurement (host side).

    Arguments
    ---------
    data:
        ``FitData`` or a ``tmmax.io.Measurement``.
    backend:
        ``"lm"`` (pure JAX) or ``"scipy"``.
    scan:
        ``{name: values}``: compute the cost on this grid first and start from the ``top_k`` best points. Use it for the thickness
        of any film with more than one fringe; such a cost has many minima.
    absolute_sigma:
        ``True`` trusts ``sigma``; ``False`` rescales the errors with the reduced chi-square.
    """
    problem = bind(model, data)
    opt, cov, space = solve(
        residual,
        model.start,
        model.specs,
        problem,
        backend=backend,
        scan=scan,
        top_k=top_k,
        absolute_sigma=absolute_sigma,
        **kw,
    )
    return FitResult(opt, cov, element_names(opt.params), model, problem, space)

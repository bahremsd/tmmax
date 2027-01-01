"""``n`` and ``k`` of one layer at every wavelength on its own, without a dispersion model."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ..api import spectrum
from ..materials import Constant, Tabulated
from ..materials.types import MaterialMeta
from ..optim import Param, covariance, levenberg_marquardt, make_space
from .freeform import smoothness
from .least_squares import least_squares
from .model import QUANTITIES, make_model

__all__ = ["PointwiseResult", "find_branch_jumps", "pointwise_nk", "smooth_refine", "to_material"]


class PointwiseResult(NamedTuple):
    """Arrays ``(n_wl,)``."""

    wavelength: Array
    n: Array
    k: Array
    sigma_n: Array
    sigma_k: Array
    corr_nk: Array
    cost: Array
    status: Array  # tmmax.optim status codes
    rank: Array  # 2 when the data fix both n and k


@partial(jax.jit, static_argnames=("unknown", "quantity", "polarization", "strategy", "batch_size", "max_steps", "reverse"))
def _solve(stack, data, start, space, unknown, quantity, polarization, strategy, batch_size, max_steps, reverse):
    def residual(params, row):
        wl, y, sigma = row
        materials = list(stack.materials)
        materials[unknown] = Constant(params["n"], params["k"])
        out = spectrum(stack.with_materials(materials), wl[None], data.angle, polarization=polarization)
        return (quantity(out)[..., 0] - y) / sigma

    def one(u0, row):
        opt = levenberg_marquardt(residual, u0, row, space=space, max_steps=max_steps)
        cov = covariance(residual, opt.params, row, space=space)
        sigma_k, sigma_n = cov.se_x  # elements are ordered by name
        return opt.params, (opt.params["n"], opt.params["k"], sigma_n, sigma_k, cov.corr_x[0, 1], opt.value, opt.status, cov.rank)

    rows = data.wavelength, jnp.moveaxis(data.y, -1, 0), jnp.moveaxis(data.sigma, -1, 0)
    if strategy == "parallel":
        out = lax.map(lambda x: one(*x)[1], (start, rows), batch_size=batch_size)
    else:
        end = -1 if reverse else 0
        out = lax.scan(one, jax.tree_util.tree_map(lambda x: x[end], start), rows, reverse=reverse)[1]
    return PointwiseResult(data.wavelength, *out)


def pointwise_nk(
    stack,
    unknown: int,
    data,
    nk_start,
    *,
    quantity="T",
    polarization="u",
    strategy="parallel",
    n_bounds=(0.1, 10.0),
    k_min=0.0,
    batch_size=None,
    max_steps=100,
    reverse=False,
) -> PointwiseResult:
    """Solve for ``(n, k)`` of ``stack.materials[unknown]`` at every wavelength of grid data.

    Arguments
    ---------
    nk_start:
        Complex start values ``(n_wl,)`` or a pair ``(n, k)``, for example from a fitted model.
    strategy:
        ``"parallel"`` starts every wavelength from ``nk_start``. ``"sequential"`` starts from the neighbour before, which avoids jumps
        to a wrong solution branch; begin at the transparent end (``reverse=True`` for the longest wavelength).

    There must be at least three numbers per wavelength, for example two angles of N, C, S or R and T at two angles.
    """
    if strategy not in ("parallel", "sequential"):
        raise ValueError(f"strategy must be 'parallel' or 'sequential', got {strategy!r}")
    fn = QUANTITIES[quantity] if isinstance(quantity, str) else quantity
    dtype = jnp.result_type(float)
    data = type(data)(*(jnp.atleast_1d(jnp.asarray(x, dtype)) for x in data))
    per_wl = int(np.prod(data.y.shape[:-1]))
    if per_wl < 3:
        raise ValueError(f"{per_wl} numbers per wavelength cannot fix n and k with an error bar; measure more angles or R and T")
    if isinstance(nk_start, tuple):
        n0, k0 = nk_start
    else:
        nk_start = np.asarray(nk_start)
        n0, k0 = nk_start.real, nk_start.imag
    start = {name: jnp.broadcast_to(jnp.asarray(v, dtype), data.wavelength.shape) for name, v in (("n", n0), ("k", k0))}
    start["k"] = jnp.maximum(start["k"], k_min)
    middle = {"n": float(jnp.clip(jnp.median(start["n"]), *n_bounds)), "k": max(float(jnp.median(start["k"])), k_min)}
    space = make_space(
        {k: jnp.asarray(v, dtype) for k, v in middle.items()},
        {"n": Param(lower=n_bounds[0], upper=n_bounds[1], scale=1.0, transform="box"), "k": Param(lower=k_min, scale=1.0, transform="box")},
    )
    polarization = "both" if quantity == "NCS" else polarization
    return _solve(stack, data, start, space, unknown, fn, polarization, strategy, batch_size, max_steps, reverse)


def to_material(result: PointwiseResult, *, name="pointwise") -> Tabulated:
    """The solution as a tabulated material."""
    wl = np.asarray(result.wavelength, float)
    meta = MaterialMeta(name, wl_min_m=float(wl.min()), wl_max_m=float(wl.max()))
    return Tabulated(result.wavelength, result.n, result.k, meta=meta)


def find_branch_jumps(result: PointwiseResult, *, max_jump: float = 0.2) -> np.ndarray:
    """Positions ``i`` where ``n`` changes by more than ``max_jump`` between points ``i`` and ``i + 1``."""
    return np.flatnonzero(np.abs(np.diff(np.asarray(result.n, float))) > max_jump)


def smooth_refine(
    result: PointwiseResult,
    stack,
    unknown: int,
    data,
    *,
    weight: float = 100.0,
    quantity="T",
    polarization="u",
    k_min=0.0,
    **kw,
):
    """Second stage: all wavelengths together, with a penalty ``weight`` on the second differences of ``n`` and ``k``."""
    materials = list(stack.materials)
    materials[unknown] = to_material(result)
    names = f"materials[{unknown}].n", f"materials[{unknown}].k"
    model = make_model(
        stack.with_materials(materials),
        {names[0]: Param(scale=1.0), names[1]: Param(lower=k_min, scale=1.0, transform="box")},
        quantity=quantity,
        polarization=polarization,
        regularizers=(smoothness(*names, weight=weight),),
    )
    return least_squares(model, data, **kw)

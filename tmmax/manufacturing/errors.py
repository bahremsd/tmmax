"""Random thickness errors of a deposition run.

Relative errors multiply and absolute errors add: ``d = d_nominal * prod(1 + e_rel) + sum(e_abs)``. Row ``i`` of a sample depends only on
``(key, i)``, so larger samples extend smaller ones, and the same key gives the same draws for every size of the errors.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax
from jax.typing import ArrayLike

__all__ = [
    "AbsoluteNormal",
    "AbsoluteUniform",
    "Compose",
    "GlobalScale",
    "MaterialScale",
    "RateDrift",
    "RelativeNormal",
    "RelativeUniform",
    "check_error_model",
    "draw_thickness",
    "error_covariance",
    "sample_thicknesses",
]


class RelativeNormal(NamedTuple):
    """Independent relative errors, for example 0.01 for 1 %."""

    sigma: ArrayLike


class AbsoluteNormal(NamedTuple):
    """Independent errors in metres."""

    sigma_m: ArrayLike


class RelativeUniform(NamedTuple):
    """Independent relative errors between ``-half_width`` and ``+half_width``."""

    half_width: ArrayLike


class AbsoluteUniform(NamedTuple):
    """Independent errors in metres between ``-half_width_m`` and ``+half_width_m``."""

    half_width_m: ArrayLike


class MaterialScale(NamedTuple):
    """One relative error per material and run, shared by all its layers: the tooling factor."""

    sigma: ArrayLike  # (n_materials,) or a number


class GlobalScale(NamedTuple):
    """One relative error for all layers of a run."""

    sigma: ArrayLike


class RateDrift(NamedTuple):
    """Relative errors that change slowly during the run: correlation ``rho**lag`` in deposition order."""

    sigma: ArrayLike
    rho: ArrayLike


class Compose(NamedTuple):
    """Several error sources together."""

    models: tuple


def _parts(model):
    return tuple(p for m in model.models for p in _parts(m)) if isinstance(model, Compose) else (model,)


def deposition_permutation(order, n: int) -> np.ndarray:
    """Entry ``k`` is the list position of the ``k``-th deposited layer."""
    if isinstance(order, str):
        if order == "from_exit":
            return np.arange(n)[::-1].copy()
        if order == "from_incidence":
            return np.arange(n)
        raise ValueError(f"deposition_order must be 'from_exit', 'from_incidence' or a permutation, got {order!r}")
    order = np.asarray(order, int)
    if sorted(order.tolist()) != list(range(n)):
        raise ValueError(f"deposition_order is not a permutation of {n} layers")
    return order


def _ids(material_ids):
    if material_ids is None:
        raise ValueError("MaterialScale needs material_ids: use stack.layout[1:-1]")
    return jnp.asarray(material_ids)


def draw_thickness(model, key, nominal, material_ids=None, order="from_exit", clip_min=0.0) -> Array:
    """One produced thickness vector ``(N,)``. Pure."""
    nominal = jnp.asarray(nominal)
    n, dtype = nominal.shape[0], nominal.dtype
    factor, extra = jnp.ones(n, dtype), jnp.zeros(n, dtype)
    for i, m in enumerate(_parts(model)):
        k = jax.random.fold_in(key, i)
        if isinstance(m, RelativeNormal):
            factor = factor * (1 + m.sigma * jax.random.normal(k, (n,), dtype))
        elif isinstance(m, RelativeUniform):
            factor = factor * (1 + m.half_width * jax.random.uniform(k, (n,), dtype, -1, 1))
        elif isinstance(m, AbsoluteNormal):
            extra = extra + m.sigma_m * jax.random.normal(k, (n,), dtype)
        elif isinstance(m, AbsoluteUniform):
            extra = extra + m.half_width_m * jax.random.uniform(k, (n,), dtype, -1, 1)
        elif isinstance(m, GlobalScale):
            factor = factor * (1 + m.sigma * jax.random.normal(k, (), dtype))
        elif isinstance(m, MaterialScale):
            ids = _ids(material_ids)
            # one draw per material number, whatever the length of the stack
            own = jax.vmap(lambda i, k=k: jax.random.normal(jax.random.fold_in(k, i), (), dtype))(ids)
            sigma = jnp.asarray(m.sigma, dtype)
            factor = factor * (1 + (sigma if sigma.ndim == 0 else sigma[ids]) * own)
        elif isinstance(m, RateDrift):
            rho = jnp.asarray(m.rho, dtype)
            white = jax.random.normal(k, (n,), dtype)

            def step(e, w, rho=rho):
                e = rho * e + jnp.sqrt(1 - rho**2) * w
                return e, e

            _, later = lax.scan(step, white[0], white[1:])
            e = jnp.concatenate([white[:1], later])
            factor = factor * (1 + m.sigma * jnp.zeros(n, dtype).at[deposition_permutation(order, n)].set(e))
        else:
            raise TypeError(f"unknown error model {type(m).__name__}")
    return jnp.maximum(nominal * factor + extra, clip_min).astype(dtype)


def _static_order(order):
    return order if isinstance(order, str) else tuple(int(i) for i in order)


@partial(jax.jit, static_argnames=("n_samples", "order"))
def _sample(model, key, nominal, material_ids, clip_min, offset, n_samples, order):
    draw = lambda i: draw_thickness(model, jax.random.fold_in(key, i), nominal, material_ids, order, clip_min)  # noqa: E731
    return jax.vmap(draw)(offset + jnp.arange(n_samples))


def sample_thicknesses(
    model, key, nominal, *, n_samples: int, material_ids=None, deposition_order="from_exit", clip_min=0.0, sample_offset=0
) -> Array:
    """``(n_samples, N)`` produced thicknesses in metres.

    ``deposition_order="from_exit"`` means that the layer next to the exit medium (the substrate) is deposited first; a permutation gives
    the list position of every deposited layer. ``sample_offset`` continues an earlier sample.
    """
    nominal = jnp.asarray(nominal)
    return _sample(model, key, nominal, material_ids, clip_min, sample_offset, n_samples, _static_order(deposition_order))


def error_covariance(model, nominal, material_ids=None, deposition_order="from_exit") -> Array:
    """Covariance ``(N, N)`` of the thicknesses in m^2, to first order in the errors. Pure."""
    d = jnp.asarray(nominal)
    n = d.shape[0]
    eye, rel, extra = jnp.eye(n, dtype=d.dtype), jnp.zeros((n, n), d.dtype), jnp.zeros((n, n), d.dtype)
    for m in _parts(model):
        if isinstance(m, RelativeNormal):
            rel = rel + eye * jnp.square(m.sigma)
        elif isinstance(m, RelativeUniform):
            rel = rel + eye * jnp.square(m.half_width) / 3
        elif isinstance(m, AbsoluteNormal):
            extra = extra + eye * jnp.square(m.sigma_m)
        elif isinstance(m, AbsoluteUniform):
            extra = extra + eye * jnp.square(m.half_width_m) / 3
        elif isinstance(m, GlobalScale):
            rel = rel + jnp.square(m.sigma)
        elif isinstance(m, MaterialScale):
            ids = _ids(material_ids)
            sigma = jnp.asarray(m.sigma, d.dtype)
            own = jnp.broadcast_to(sigma, (n,)) if sigma.ndim == 0 else sigma[ids]
            rel = rel + jnp.where(ids[:, None] == ids[None, :], own[:, None] * own[None, :], 0)
        elif isinstance(m, RateDrift):
            place = np.argsort(deposition_permutation(deposition_order, n))
            lag = np.abs(place[:, None] - place[None, :])
            rel = rel + jnp.square(m.sigma) * jnp.asarray(m.rho, d.dtype) ** lag
        else:
            raise TypeError(f"unknown error model {type(m).__name__}")
    return d[:, None] * rel * d[None, :] + extra


def check_error_model(model, nominal, material_ids=None) -> None:
    """Raise on negative sizes, wrong lengths and errors that look like percent or nanometres (host side)."""
    n = np.size(nominal)
    for m in _parts(model):
        name, first = type(m).__name__, np.asarray(m[0], float)
        if (first < 0).any():
            raise ValueError(f"{name}: the size of an error cannot be negative")
        if isinstance(m, MaterialScale):
            ids = np.asarray(_ids(material_ids))
            if first.ndim and ids.max() >= first.size:
                raise ValueError(f"MaterialScale has {first.size} entries but the stack uses material {ids.max()}")
        elif first.ndim and first.size != n:
            raise ValueError(f"{name} has {first.size} entries for {n} layers")
        relative = not isinstance(m, (AbsoluteNormal, AbsoluteUniform))
        if relative and (first > 0.5).any():
            raise ValueError(f"{name}: {first.max():g} means {first.max():.0%}; relative errors are fractions (1 % = 0.01)")
        if not relative and (first > 1e-6).any():
            raise ValueError(f"{name}: {first.max():g} m is more than a micrometre; absolute errors are in metres")
        if isinstance(m, RateDrift) and not (np.abs(np.asarray(m.rho, float)) < 1).all():
            raise ValueError("RateDrift needs |rho| < 1")
